using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Mathematics;
using UnityEngine;

namespace Loam
{
    /// <summary>
    /// Dense voxel volume. Each grid point stores ground density (0 = air, 255 = solid, surface at <see cref="Iso"/>),
    /// a ground material index and a liquid (type 0 = none, amount 0..255).
    /// Layout is Y-major so "below" is <c>index - LayerStride</c>.
    /// Coordinates are voxel units; world = voxel * <see cref="VoxelSize"/> (grid origin at world origin).
    /// </summary>
    public sealed class VoxelGrid : IDisposable
    {
        public const byte Iso = 128;
        public const byte FullLiquid = 255;

        /// <summary>Density change per cell across an untouched surface (what <see cref="SurfaceDensity"/> writes).</summary>
        public const float SurfaceSharpness = 64f;

        /// <summary>
        /// The density of a cell at height <paramref name="y"/> under a smooth, untouched surface at
        /// <paramref name="surface"/> (cells): how a generator fills the grid, and what <see cref="TurfCover"/> compares with.
        /// </summary>
        /// <summary>
        /// How high a column's ground stands near level <paramref name="y"/> (cells: a full cell's top is its y + 1): the top of
        /// the ground there — up from <paramref name="y"/> while the cells hold ground, else down to the first that does, never
        /// across air (a cave's roof is not its floor's ground) and no more than <paramref name="reach"/> cells — with what
        /// that cell holds and the soft layer over it (its part-filled cells, a film over a soft cell too). Returns
        /// y − reach − 1 when no ground lies that near.
        /// <para>The one measure the soil's slope rules use: the creep (<see cref="SoilSimulation"/>) and ground laid at its
        /// angle (<see cref="VoxelEditor.DepositAtRepose"/>). They used two: the creep left the soft layer out, so a column
        /// built up to its angle by the one was too steep for the other — ground laid crept back out, was laid again and
        /// crept again, every frame, and the ground under a heap going into it shook by centimetres.</para>
        /// </summary>
        public static float ColumnLevel(System.ReadOnlySpan<byte> density, int sizeX, int sizeY, int sizeZ, int x, int z, int y, int reach)
        {
            var stride = sizeX * sizeZ;
            var column = z * sizeX + x;
            y = y < 1 ? 1 : y > sizeY - 2 ? sizeY - 2 : y;
            var top = -1;
            if (density[y * stride + column] >= Iso)
            {
                top = y;
                for (var k = 0; k < reach && top + 1 <= sizeY - 2 && density[(top + 1) * stride + column] >= Iso; k++) top++;
            }
            else
            {
                for (var yy = y - 1; yy >= 1 && yy >= y - reach; yy--)
                {
                    if (density[yy * stride + column] < Iso) continue;
                    top = yy;
                    break;
                }
            }

            if (top < 0) return y - reach - 1;
            var level = top + density[top * stride + column] / 255f;
            // The soft layer over it: the part-filled cells up to the first empty one (two at most). A film over a soft cell
            // counts as soon as it lies there — not only once the cell under it has filled past the iso: the level jumped by
            // the film then, and ground laid at its angle was too steep a moment later and crept on (laid, then taken).
            for (var k = 1; k <= 2 && top + k <= sizeY - 1; k++)
            {
                var over = density[(top + k) * stride + column];
                if (over == 0 || over >= Iso) break;
                level += over / 255f;
            }

            return level;
        }

        /// <summary>
        /// <see cref="ColumnLevel"/> in density units (255 a cell): the same level, counted exactly. (In floats,
        /// (a/255 − b/255)·255 lands a hair either side of a whole number — differently in Mono, IL2CPP and Burst — and ground
        /// laid at its angle came out of one a unit off what it was from another.)
        /// </summary>
        public static int ColumnUnits(System.ReadOnlySpan<byte> density, int sizeX, int sizeY, int sizeZ, int x, int z, int y, int reach)
        {
            var stride = sizeX * sizeZ;
            var column = z * sizeX + x;
            y = y < 1 ? 1 : y > sizeY - 2 ? sizeY - 2 : y;
            var top = -1;
            if (density[y * stride + column] >= Iso)
            {
                top = y;
                for (var k = 0; k < reach && top + 1 <= sizeY - 2 && density[(top + 1) * stride + column] >= Iso; k++) top++;
            }
            else
            {
                for (var yy = y - 1; yy >= 1 && yy >= y - reach; yy--)
                {
                    if (density[yy * stride + column] < Iso) continue;
                    top = yy;
                    break;
                }
            }

            if (top < 0) return (y - reach - 1) * 255;
            var units = top * 255 + density[top * stride + column];
            for (var k = 1; k <= 2 && top + k <= sizeY - 1; k++)
            {
                var over = density[(top + k) * stride + column];
                if (over == 0 || over >= Iso) break;
                units += over;
            }

            return units;
        }

        /// <summary>
        /// The highest level (as <see cref="ColumnLevel"/> measures it) at which a column's ground is drawn no higher than
        /// <paramref name="height"/> (cells: the drawn ground is where the density crosses <see cref="Iso"/>).
        /// </summary>
        public static float CeilingLevel(float height)
        {
            var y = math.floor(height);
            var f = height - y;
            return f < 0.5f ? y + Iso / (1f - f) / 255f : y + 1f + (255f - (255 - Iso) / f) / 255f;
        }

        public static byte SurfaceDensity(float surface, int y) =>
            (byte)UnityEngine.Mathf.Clamp(UnityEngine.Mathf.RoundToInt(Iso + (surface - y) * SurfaceSharpness), 0, 255);

        public VoxelGrid(int sizeX, int sizeY, int sizeZ, float voxelSize)
        {
            SizeX = sizeX;
            SizeY = sizeY;
            SizeZ = sizeZ;
            VoxelSize = voxelSize;
            LayerStride = sizeX * sizeZ;
            var n = sizeX * sizeY * sizeZ;
            Density = new byte[n];
            Material = new byte[n];
            LiquidType = new byte[n];
            LiquidAmount = new byte[n];
            Loose = new byte[n];
            Surface = new float[sizeX * sizeZ];
        }

        public int SizeX { get; }
        public int SizeY { get; }
        public int SizeZ { get; }
        public float VoxelSize { get; }
        public int LayerStride { get; }
        public int Length => Density.Length;

        public byte[] Density { get; }
        public byte[] Material { get; }
        /// <summary>0 = none, otherwise liquid definition index + 1.</summary>
        public byte[] LiquidType { get; }
        public byte[] LiquidAmount { get; }
        /// <summary>1 = disturbed ground (dumped soil, collapse debris, rubble): granular whatever its material.</summary>
        public byte[] Loose { get; }
        /// <summary>Original (generated) surface height in voxels per column, for depth queries.</summary>
        public float[] Surface { get; }

        public int Index(int x, int y, int z) => (y * SizeZ + z) * SizeX + x;

        // ------------------------------------------------------------------ native views (Burst jobs)
        // The byte[] arrays stay the source of truth (generator, saves, tests). Jobs see the same memory through
        // NativeArrays over pinned handles — created on first use, released in Dispose.

        private GCHandle[] _pins;
        private bool _disposed;
        private NativeArray<byte> _nDensity, _nMaterial, _nLiquidType, _nLiquidAmount, _nLoose;
#if ENABLE_UNITY_COLLECTIONS_CHECKS
        private AtomicSafetyHandle[] _safety;
#endif

        public NativeArray<byte> NativeDensity { get { EnsureNative(); return _nDensity; } }
        public NativeArray<byte> NativeMaterial { get { EnsureNative(); return _nMaterial; } }
        public NativeArray<byte> NativeLiquidType { get { EnsureNative(); return _nLiquidType; } }
        public NativeArray<byte> NativeLiquidAmount { get { EnsureNative(); return _nLiquidAmount; } }
        public NativeArray<byte> NativeLoose { get { EnsureNative(); return _nLoose; } }

        private unsafe void EnsureNative()
        {
            if (_pins != null) return;
            if (_disposed) throw new ObjectDisposedException(nameof(VoxelGrid), "Native views requested after Dispose.");
            var arrays = new[] { Density, Material, LiquidType, LiquidAmount, Loose };
            _pins = new GCHandle[arrays.Length];
            var views = new NativeArray<byte>[arrays.Length];
#if ENABLE_UNITY_COLLECTIONS_CHECKS
            _safety = new AtomicSafetyHandle[arrays.Length];
#endif
            for (var i = 0; i < arrays.Length; i++)
            {
                _pins[i] = GCHandle.Alloc(arrays[i], GCHandleType.Pinned);
                views[i] = NativeArrayUnsafeUtility.ConvertExistingDataToNativeArray<byte>(
                    (void*)_pins[i].AddrOfPinnedObject(), arrays[i].Length, Allocator.None);
#if ENABLE_UNITY_COLLECTIONS_CHECKS
                _safety[i] = AtomicSafetyHandle.Create();
                NativeArrayUnsafeUtility.SetAtomicSafetyHandle(ref views[i], _safety[i]);
#endif
            }

            _nDensity = views[0];
            _nMaterial = views[1];
            _nLiquidType = views[2];
            _nLiquidAmount = views[3];
            _nLoose = views[4];
        }

        // ------------------------------------------------------------------ the ground as it is drawn

        /// <summary>Nothing drawn in a cell (<see cref="NativeVertex"/>): no surface crosses it, or its chunk is not drawn yet.</summary>
        public const int NoVertex = 0;
        /// <summary><see cref="NativeVertex"/>: the mesher drew a vertex in the cell (where: the low 24 bits, <see cref="PackVertex"/>).</summary>
        public const int HasVertex = 1 << 28;
        /// <summary>
        /// <see cref="NativeVertex"/>: the mesher drew a face across the edge from the cell's first corner (x, y, z) along
        /// +x (+y, +z) — the quad of the four cells round that edge.
        /// </summary>
        public const int EdgeX = 1 << 24, EdgeY = 1 << 25, EdgeZ = 1 << 26, Edges = EdgeX | EdgeY | EdgeZ;
        /// <summary><see cref="NativeVertex"/>: the cell's first corner was ground when its faces were drawn (which way they face).</summary>
        public const int CornerSolid = 1 << 27;
        /// <summary>Cells per unit of a <see cref="NativeVertex"/> offset (±1.5 cells round the cell's middle: 6 mm a unit at half-metre cells).</summary>
        public const float VertexUnit = 1.5f / 127f;
        /// <summary>
        /// Cells along a side of a block of <see cref="NativeVertex"/> whose vertices' offsets are bounded together (the
        /// bounds follow the cells in the array).
        /// </summary>
        public const int VertexBlock = 8;
        /// <summary>A block's bound when a vertex in it may lie anywhere and any layer may have faces (a chunk not aligned to the blocks drew it).</summary>
        public const int AnyVertexBound = unchecked((int)0xFF7F7F7F);
        /// <summary>How many blocks of <see cref="VertexBlock"/> cells cover <paramref name="cells"/> cells.</summary>
        public static int VertexBlocks(int cells) => (cells + VertexBlock - 1) / VertexBlock;
        private NativeArray<int> _vertex;

        /// <summary>
        /// The ground as it is drawn, per cell: where the mesh has its vertex in it (from the cell's middle, packed by
        /// <see cref="PackVertex"/>; <see cref="HasVertex"/>), which edges from its first corner the mesh drew a face
        /// across (<see cref="EdgeX"/>, <see cref="EdgeY"/>, <see cref="EdgeZ"/>) and which way they face
        /// (<see cref="CornerSolid"/>); <see cref="NoVertex"/> where nothing is drawn. The mesh is smoothed out of the
        /// density (<see cref="SurfaceRelax"/>): the lumpy density of a fresh heap stands up to ~0.4 m off the mound one
        /// sees, and grains that lay on the density lay in the air over it. Written by <see cref="SurfaceNetsJob"/> as it
        /// builds a chunk's mesh; <see cref="GranularSolver"/> rebuilds the faces round a grain from it — the very
        /// triangles the collider is cooked from, as they were drawn, not as the density has changed since (a heap's
        /// ground changes every frame, its mesh a frame later: faces made of the new density's edges and the old mesh's
        /// vertices stood in the air, and the clods hopped on them) — and lays it on them. Created on first use.
        /// <para>
        /// After the cells (from index <see cref="Length"/>), one entry per block of <see cref="VertexBlock"/>³ cells (x
        /// fastest, then z, then y): the farthest any vertex drawn in the block lies off its cell's middle along x, y and z
        /// (bytes 0, 1, 2, in <see cref="VertexUnit"/>s), and which of its layers of cells have a face drawn from a cell
        /// (byte 3, bit y − the block's lowest y), written with the vertices. A grain's look at the ground passes over the
        /// faces that cannot be near it by these, without reading them — and a grain in the air looks no further.
        /// </para>
        /// </summary>
        public NativeArray<int> NativeVertex { get { EnsureVertex(); return _vertex; } }
        /// <summary>Whether anything draws the ground off the grid (<see cref="NativeVertex"/> was asked for).</summary>
        public bool IsDrawn => _vertex.IsCreated;

        /// <summary>A vertex's place in its cell (cells, from the cell's middle), packed for <see cref="NativeVertex"/> (with <see cref="HasVertex"/>).</summary>
        public static int PackVertex(float3 offset)
        {
            var q = math.clamp((int3)math.round(offset / VertexUnit), -127, 127);
            return (q.x & 0xFF) | ((q.y & 0xFF) << 8) | ((q.z & 0xFF) << 16) | HasVertex;
        }

        /// <summary>The vertex of cell (<paramref name="x"/>, <paramref name="y"/>, <paramref name="z"/>) in grid space (cells), from <see cref="PackVertex"/>.</summary>
        public static float3 UnpackVertex(int packed, int x, int y, int z) =>
            new float3(x + 0.5f + (sbyte)(packed & 0xFF) * VertexUnit, y + 0.5f + (sbyte)((packed >> 8) & 0xFF) * VertexUnit,
                z + 0.5f + (sbyte)((packed >> 16) & 0xFF) * VertexUnit);

        /// <summary>
        /// A mesher's vertex <paramref name="cell"/> (grid space) of cell (<paramref name="x"/>, <paramref name="y"/>,
        /// <paramref name="z"/>) as <see cref="NativeVertex"/> keeps it (to a <see cref="VertexUnit"/>): what
        /// <see cref="QuadCut"/> is asked with, by the meshers and by what reads the faces back, so all cut a quad alike.
        /// </summary>
        public static float3 KeptVertex(float3 cell, int x, int y, int z) =>
            UnpackVertex(PackVertex(cell - new float3(x + 0.5f, y + 0.5f, z + 0.5f)), x, y, z);

        /// <summary><see cref="QuadCut"/>: the quad cut along a–c into (a, b, c) and (a, c, d).</summary>
        public const int QuadAsWound = 0;
        /// <summary><see cref="QuadCut"/>: the quad cut along b–d instead, into (a, b, d) and (b, c, d).</summary>
        public const int QuadOtherDiagonal = 1;
        /// <summary><see cref="QuadCut"/>'s <c>squashed</c>: the first (second) triangle of the cut.</summary>
        public const int QuadTurnFirst = 2, QuadTurnSecond = 4;
        /// <summary>
        /// <see cref="NativeVertex"/>: the folded triangles (<see cref="QuadCut"/>) of the quad round the cell's X (Y, Z)
        /// edge face against their normal (<see cref="SquashedNormal"/>) — the way the ground round them faces (the
        /// vertices' normals said so when the mesher drew them).
        /// </summary>
        public const int TurnX = 1 << 29, TurnY = 1 << 30, TurnZ = unchecked(1 << 31);
        /// <summary>
        /// <see cref="QuadCut"/>: a triangle faces firmly along its edge if turned less than 60° from it (the cosine).
        /// </summary>
        public const float Firmly = 0.5f;
        /// <summary>
        /// <see cref="QuadCut"/>: how far past its quarter round the edge a vertex may lie (cells) and its quad still be a
        /// step's side, not a step squashed flat.
        /// </summary>
        public const float PastQuarter = 0.15f;
        /// <summary>
        /// <see cref="QuadCut"/>: a quad is pinched if one of its two cuts folds a triangle farther than this past its
        /// edge's plane (the sine: about 15°) — its corners crossed by the rounding, not by a hair of the relief.
        /// </summary>
        public const float Pinched = 0.25f;

        /// <summary>
        /// How the meshers cut the quad round a grid edge into its two triangles and which way each faces — and the same
        /// for what reads the faces back (<see cref="NativeVertex"/>): the very triangles the collider has. The quad's
        /// corners <paramref name="a"/>–<paramref name="d"/> (<see cref="KeptVertex"/>) are wound as for ground on the
        /// edge's low corner (cross(b − a, c − a) along +<paramref name="axis"/> for a flat quad); the edge runs through
        /// the lowest corner of <paramref name="c"/>'s cell, <paramref name="cell"/> (each corner's cell lies in its own
        /// quarter round it: a below both of the other axes, b past the first, c past both, d past the second).
        /// <para>
        /// Cut along a–c, as wound, unless a triangle of that cut is turned farther than 60° from its edge
        /// (<see cref="Firmly"/>) and the other cut's worse triangle is turned less. Each triangle faces its edge's air
        /// corner (Surface Nets' rule) — a small step's side squashed nearly flat in the floor beside it too: it faces
        /// the way its step does, and seen past the step's lip it is the step's own face. Only a triangle folded back
        /// over its edge (facing against it, <paramref name="squashed"/>: <see cref="QuadTurnFirst"/>,
        /// <see cref="QuadTurnSecond"/>) says nothing of which way is out: rounded (<see cref="SurfaceRelax"/>), a small
        /// step's vertices may sink past its edge. So does a triangle turned farther than 60° from its edge in a pinched
        /// quad — one of its two cuts folds a triangle farther than 15° back (<see cref="Pinched"/>): seen along the edge,
        /// its corners make no convex quad — whose vertices left their quarters round it (by more than
        /// <see cref="PastQuarter"/>): a step squashed flat, its side lying in the floor, facing down as often as up.
        /// Corners that still make a convex quad make a wall, however tilted — the underside of a bump's top reaching out
        /// past its foot faces down, and rightly: it is under the lip. The marked
        /// ones face together the way the ground round them faces (<see cref="Windings"/>; the mesher keeps it in
        /// <see cref="TurnX"/>).
        /// </para>
        /// <para>
        /// Loam 0.3.4 cut every quad as wound and faced each triangle along its edge: a side folded into a floor faced
        /// down into it — a body on it was pushed into the ground (a find on a crater's slumping floor, 3–5 cm every
        /// physics step), and the ground seen from above had a hole there. 0.3.5's first rule turned every triangle
        /// farther than 60° from its edge the way the ground round it faced: seen slanting past a small step's lip, such
        /// a side faced away and the ground was seen through in slits (132–300 of 340 000 rays on flat ground whose top
        /// lay on a layer of grid corners); then it turned them in every quad whose vertices left their quarters, and a
        /// lip's underside, turned up, was seen through by a camera looking in low under the lip (2 pixels in 4 frames of a
        /// blast filmed four times slower). Smooth ground's quads are as they were.
        /// </para>
        /// </summary>
        public static int QuadCut(float3 a, float3 b, float3 c, float3 d, int axis, int3 cell, out int squashed)
        {
            float3 ab = b - a, ac = c - a, ad = d - a;
            float first = Along(math.cross(ab, ac), axis), second = Along(math.cross(ac, ad), axis);
            var cut = QuadAsWound;
            var worse = math.min(first, second);
            var pinched = false;
            if (worse < Firmly)
            {
                float3 bc = c - b, bd = d - b;
                float otherFirst = Along(math.cross(ab, ad), axis), otherSecond = Along(math.cross(bc, bd), axis);
                var otherWorse = math.min(otherFirst, otherSecond);
                pinched = math.min(worse, otherWorse) <= -Pinched; // (one of the two cuts folds)
                if (otherWorse > worse)
                {
                    cut = QuadOtherDiagonal;
                    first = otherFirst;
                    second = otherSecond;
                }
            }

            // (The quarters round the edge: across it, its two axes u and w.)
            int u = axis == 2 ? 0 : axis + 1, w = axis == 0 ? 2 : axis - 1;
            float eu = cell[u] + PastQuarter, ew = cell[w] + PastQuarter, fu = cell[u] - PastQuarter, fw = cell[w] - PastQuarter;
            var squashedFlat = pinched && !(a[u] < eu && a[w] < ew && b[u] > fu && b[w] < ew && c[u] > fu && c[w] > fw && d[u] < eu && d[w] > fw);
            var limit = squashedFlat ? Firmly : 0f;
            squashed = (first <= 0f || first < limit ? QuadTurnFirst : 0) | (second <= 0f || second < limit ? QuadTurnSecond : 0);
            return cut;
        }

        /// <summary>The cosine of a triangle's normal <paramref name="n"/> (as wound) to its edge's axis: 0 if it has no area.</summary>
        private static float Along(float3 n, int axis)
        {
            var length = math.length(n);
            return length > 1e-9f ? n[axis] / length : 0f;
        }

        /// <summary>
        /// The folded triangles' normal (<see cref="QuadCut"/>'s <c>squashed</c>): the sum of their normals as wound. They
        /// face one way, along it or against it — the mesher says which (<see cref="TurnX"/>): the way the ground round
        /// them faces.
        /// </summary>
        public static float3 SquashedNormal(float3 a, float3 b, float3 c, float3 d, int cut, int squashed)
        {
            var n = float3.zero;
            if ((cut & QuadOtherDiagonal) != 0)
            {
                if ((squashed & QuadTurnFirst) != 0) n += math.cross(b - a, d - a);
                if ((squashed & QuadTurnSecond) != 0) n += math.cross(c - b, d - b);
            }
            else
            {
                if ((squashed & QuadTurnFirst) != 0) n += math.cross(b - a, c - a);
                if ((squashed & QuadTurnSecond) != 0) n += math.cross(c - a, d - a);
            }

            return n;
        }

        /// <summary>
        /// Whether each triangle of a quad cut as <paramref name="cut"/> is wound as given — corners as
        /// <see cref="QuadCut"/> lists them — or turned round, so that its front is out of the ground: to its edge's air
        /// corner (<paramref name="lowerSolid"/>: ground on the edge's low corner); folded, the way the folded ones
        /// face together — along their normal (<see cref="SquashedNormal"/>), or against it if
        /// <paramref name="squashedTurned"/>.
        /// </summary>
        public static void Windings(float3 a, float3 b, float3 c, float3 d, int cut, int squashed, bool lowerSolid, bool squashedTurned,
            out bool first, out bool second)
        {
            first = second = lowerSolid;
            if (squashed == 0) return;
            var other = (cut & QuadOtherDiagonal) != 0;
            var n1 = other ? math.cross(b - a, d - a) : math.cross(b - a, c - a);
            var n2 = other ? math.cross(c - b, d - b) : math.cross(c - a, d - a);
            var n = float3.zero;
            if ((squashed & QuadTurnFirst) != 0) n += n1;
            if ((squashed & QuadTurnSecond) != 0) n += n2;
            if ((squashed & QuadTurnFirst) != 0) first = math.dot(n1, n) > 0f != squashedTurned;
            if ((squashed & QuadTurnSecond) != 0) second = math.dot(n2, n) > 0f != squashedTurned;
        }

        private void EnsureVertex()
        {
            if (_vertex.IsCreated) return;
            if (_disposed) throw new ObjectDisposedException(nameof(VoxelGrid), "Vertex requested after Dispose.");
            // (cleared: NoVertex, and no vertex in any block)
            _vertex = new NativeArray<int>(Density.Length + VertexBlocks(SizeX) * VertexBlocks(SizeY) * VertexBlocks(SizeZ), Allocator.Persistent);
        }

        /// <summary>Releases the pinned native views (no-op if no job ever used them).</summary>
        // ------------------------------------------------------------------ solid boxes

        /// <summary>The most solid boxes a field holds (<see cref="SetSolids"/>); more are left out.</summary>
        public const int MaxSolids = 64;

        private readonly SolidBox[] _solids = new SolidBox[MaxSolids];
        private NativeArray<float> _ceiling;
        private readonly List<int> _roofed = new List<int>(), _freed = new List<int>(), _oldCols = new List<int>();
        private readonly List<float> _oldCaps = new List<float>();

        /// <summary>How many solid boxes lie in the field (<see cref="SetSolids"/>).</summary>
        public int SolidCount { get; private set; }

        /// <summary>Goes up each time the solid boxes change.</summary>
        public int SolidsVersion { get; private set; }

        /// <summary>Solid box <paramref name="k"/> (0 … <see cref="SolidCount"/> − 1), in the grid's space (m from its origin).</summary>
        public SolidBox Solid(int k) => _solids[k];

        /// <summary>
        /// Things lying in the field that are not ground — a conveyor belt, a crate — as boxes in the grid's space (m from its
        /// origin): the first <paramref name="count"/> of <paramref name="boxes"/>, at most <see cref="MaxSolids"/>. Set them
        /// again when they move (boxes that did not change cost nothing).
        /// <para>The grains collide with them as with the ground (<see cref="GranularSolver"/>). And the ground never rises
        /// into one: no column under a box, or a cell from it, takes ground above the box's underside — not ground laid at
        /// its angle (<see cref="VoxelEditor.DepositAtRepose"/>), not ground creeping down a slope
        /// (<see cref="SoilSimulation"/>), not a clod going into the ground: that stays a clod, leaning on the box, until
        /// the box goes. (The ground knew no boxes: ground thrown against a conveyor belt ran in under it at its angle, and
        /// the ground drawn under its edge rose with the heap against its side — a 0.5 m cell smears it half a metre in —
        /// until physics lifted the belt off.)</para>
        /// </summary>
        public void SetSolids(SolidBox[] boxes, int count)
        {
            var n = boxes == null ? 0 : Math.Min(Math.Min(count, boxes.Length), MaxSolids);
            var placed = n == SolidCount;
            for (var k = 0; placed && k < n; k++) placed = Same(_solids[k], boxes[k]);
            var moving = true;
            for (var k = 0; moving && k < n; k++) moving = math.all(_solids[k].Surface == boxes[k].Surface);
            if (placed && moving) return;
            for (var k = 0; k < n; k++) _solids[k] = boxes[k];
            SolidCount = n;
            SolidsVersion++;
            if (!placed) StampCeiling(); // (only where they lie bounds the ground)
        }

        private static bool Same(in SolidBox a, in SolidBox b) =>
            math.all(a.Center == b.Center) && math.all(a.Rotation.value == b.Rotation.value) && math.all(a.Half == b.Half);

        /// <summary>
        /// Per column (z · <see cref="SizeX"/> + x): the highest its ground may stand under the solid boxes, as
        /// <see cref="ColumnLevel"/> measures it (+∞ where none is near). Read by the jobs; written by <see cref="SetSolids"/>.
        /// </summary>
        public NativeArray<float> NativeCeiling { get { EnsureCeiling(); return _ceiling; } }

        /// <summary>Whether any column has a ceiling (a solid box lies in the field).</summary>
        public bool HasCeiling => _roofed.Count > 0;

        /// <summary>How high column (<paramref name="x"/>, <paramref name="z"/>)'s ground may stand (see <see cref="NativeCeiling"/>).</summary>
        public float CeilingAt(int x, int z) => _roofed.Count == 0 ? float.PositiveInfinity : _ceiling[z * SizeX + x];

        /// <summary>
        /// Moves the columns whose ceiling went up or went away since the last call into <paramref name="into"/> (z · SizeX + x):
        /// the soil looks at them again — ground a box held back may slide now.
        /// </summary>
        public void TakeFreed(List<int> into)
        {
            into.AddRange(_freed);
            _freed.Clear();
        }

        private void EnsureCeiling()
        {
            if (_ceiling.IsCreated) return;
            if (_disposed) throw new ObjectDisposedException(nameof(VoxelGrid), "Native views requested after Dispose.");
            _ceiling = new NativeArray<float>(SizeX * SizeZ, Allocator.Persistent, NativeArrayOptions.UninitializedMemory);
            for (var i = 0; i < _ceiling.Length; i++) _ceiling[i] = float.PositiveInfinity;
        }

        private void StampCeiling()
        {
            EnsureCeiling();
            _oldCols.Clear();
            _oldCaps.Clear();
            for (var k = 0; k < _roofed.Count; k++)
            {
                var c = _roofed[k];
                _oldCols.Add(c);
                _oldCaps.Add(_ceiling[c]);
                _ceiling[c] = float.PositiveInfinity;
            }

            _roofed.Clear();
            var s = VoxelSize;
            for (var b = 0; b < SolidCount; b++)
            {
                var box = _solids[b];
                var r = new float3x3(box.Rotation);
                var extent = math.abs(r.c0) * box.Half.x + math.abs(r.c1) * box.Half.y + math.abs(r.c2) * box.Half.z;
                var lo = box.Center - extent;
                var hi = box.Center + extent;
                var x0 = Math.Max(0, (int)math.floor(lo.x / s) - 1);
                var x1 = Math.Min(SizeX - 1, (int)math.ceil(hi.x / s) + 1);
                var z0 = Math.Max(0, (int)math.floor(lo.z / s) - 1);
                var z1 = Math.Min(SizeZ - 1, (int)math.ceil(hi.z / s) + 1);
                for (var z = z0; z <= z1; z++)
                for (var x = x0; x <= x1; x++)
                {
                    // The lowest the box comes within a cell of the column: the ground drawn round a column reaches the
                    // cells beside it (a vertex lies between a column and the next).
                    var low = float.PositiveInfinity;
                    for (var dz = -1; dz <= 1; dz++)
                    for (var dx = -1; dx <= 1; dx++)
                    {
                        if (box.Bottom((x + dx) * s, (z + dz) * s, out var y)) low = math.min(low, y);
                    }

                    if (float.IsPositiveInfinity(low)) continue;
                    var col = z * SizeX + x;
                    var cap = CeilingLevel(low / s);
                    if (cap >= _ceiling[col]) continue;
                    if (float.IsPositiveInfinity(_ceiling[col])) _roofed.Add(col);
                    _ceiling[col] = cap;
                }
            }

            for (var k = 0; k < _oldCols.Count; k++)
            {
                if (_ceiling[_oldCols[k]] > _oldCaps[k]) _freed.Add(_oldCols[k]);
            }
        }

        public void Dispose()
        {
            _disposed = true;
            if (_vertex.IsCreated) _vertex.Dispose();
            if (_ceiling.IsCreated) _ceiling.Dispose();
            if (_pins == null) return;
#if ENABLE_UNITY_COLLECTIONS_CHECKS
            foreach (var h in _safety) AtomicSafetyHandle.Release(h);
            _safety = null;
#endif
            foreach (var p in _pins)
            {
                if (p.IsAllocated) p.Free();
            }

            _pins = null;
        }

        public void Decompose(int index, out int x, out int y, out int z)
        {
            y = index / LayerStride;
            var rem = index - y * LayerStride;
            z = rem / SizeX;
            x = rem - z * SizeX;
        }

        public bool InBounds(int x, int y, int z) =>
            x >= 0 && y >= 0 && z >= 0 && x < SizeX && y < SizeY && z < SizeZ;

        /// <summary>
        /// Density with edge rules: below the grid is solid, above is air, sideways clamps to the border
        /// (so the mesh simply ends at the edges instead of forming walls).
        /// </summary>
        public byte SampleDensity(int x, int y, int z)
        {
            if (y < 0) return 255;
            if (y >= SizeY) return 0;
            if (x < 0) x = 0;
            else if (x >= SizeX) x = SizeX - 1;
            if (z < 0) z = 0;
            else if (z >= SizeZ) z = SizeZ - 1;
            return Density[(y * SizeZ + z) * SizeX + x];
        }

        public bool IsSolid(int x, int y, int z) => SampleDensity(x, y, z) >= Iso;

        public float SurfaceAt(int x, int z)
        {
            x = Mathf.Clamp(x, 0, SizeX - 1);
            z = Mathf.Clamp(z, 0, SizeZ - 1);
            return Surface[z * SizeX + x];
        }

        public Vector3 WorldToVoxel(Vector3 world) => world / VoxelSize;
        public Vector3 VoxelToWorld(Vector3 voxel) => voxel * VoxelSize;

        public Vector3Int NearestCell(Vector3 world)
        {
            var v = world / VoxelSize;
            return new Vector3Int(Mathf.RoundToInt(v.x), Mathf.RoundToInt(v.y), Mathf.RoundToInt(v.z));
        }

        /// <summary>Depth (meters) of a world point below the generated surface. Negative = above ground.</summary>
        public float DepthAt(Vector3 world)
        {
            var c = NearestCell(world);
            return (SurfaceAt(c.x, c.z) * VoxelSize) - world.y;
        }
    }
}
