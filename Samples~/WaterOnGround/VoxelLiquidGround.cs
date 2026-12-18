using System;
using System.Collections.Generic;
using Rill;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using Loam;

namespace Loam.Samples
{
    /// <summary>
    /// Water on this ground: the voxel grid as the ground of the water package Rill (github.com/DmitriyBagrov92/rill — it knows
    /// nothing of voxels, and this package nothing of water; this file is all that joins them, and needs both). Where
    /// each column's open gaps are (<see cref="VoxelSpansJob"/>), on the terrain mesh that is drawn
    /// (<see cref="LiquidGroundJob"/>); and the grid's <c>LiquidType/LiquidAmount</c> bytes kept as a projection of the
    /// liquid, written after each step, for code that reads cells (soil, saves, scanner). World generation and loaded
    /// saves put liquid into the cells first: the field takes it from there when it is made.
    /// </summary>
    public sealed class VoxelLiquidGround : ILiquidGround, IDisposable
    {
        private readonly VoxelGrid _g;
        private readonly float _detail;
        private NativeArray<byte> _granular, _turf, _refresh;
        private NativeArray<short> _cellLo, _cellHi;
        private NativeList<int3> _boxes;
        private readonly HashSet<int> _groundBoxes = new HashSet<int>();

        /// <param name="granular">Per ground material: soil that soaks liquid in (true) or rock.</param>
        /// <param name="terrainDetail">Scale of the terrain mesh's small relief (<see cref="TerrainDetail"/>): 1 = as a host with textures
        /// draws its ground, 0 = plain smooth surface (tests against exact slopes).</param>
        public VoxelLiquidGround(VoxelGrid grid, bool[] granular, float terrainDetail = 1f)
        {
            _g = grid;
            _detail = terrainDetail;
            var cols = grid.SizeX * grid.SizeZ;
            _granular = new NativeArray<byte>(Math.Max(1, granular?.Length ?? 0), Allocator.Persistent);
            for (var i = 0; granular != null && i < granular.Length; i++) _granular[i] = (byte)(granular[i] ? 1 : 0);
            _turf = new NativeArray<byte>(cols, Allocator.Persistent);
            _refresh = new NativeArray<byte>(cols, Allocator.Persistent);
            _cellLo = new NativeArray<short>(cols * LiquidField.MaxSpans, Allocator.Persistent);
            _cellHi = new NativeArray<short>(cols * LiquidField.MaxSpans, Allocator.Persistent);
            _boxes = new NativeList<int3>(64, Allocator.Persistent);
        }

        /// <summary>How far a voxel edit moves the relaxed mesh (columns).</summary>
        public int Reach => SurfaceRelax.Iterations + 2;

        /// <summary>Turf on a column's open ground drinks rain (the soil kind of its floor): tell the field when it is cut or grows back.</summary>
        public void SetTurf(LiquidField field, int x, int z, bool intact)
        {
            var c = z * _g.SizeX + x;
            var v = (byte)(intact ? 1 : 0);
            if (_turf[c] == v) return;
            _turf[c] = v;
            field.MarkColumnDirty(x, z);
        }

        public void BuildSpans(NativeArray<int> columns, LiquidSpans spans, bool initial)
        {
            new VoxelSpansJob
            {
                Columns = columns, FromCells = initial, Density = _g.NativeDensity, Material = _g.NativeMaterial, Loose = _g.NativeLoose,
                CellType = _g.NativeLiquidType, CellAmount = _g.NativeLiquidAmount, Granular = _granular, Turf = _turf,
                Count = spans.Count, Floor = spans.Floor, Ceil = spans.Ceil, Depth = spans.Depth, Type = spans.Type, Mud = spans.Mud,
                Kind = spans.Kind, CellLo = _cellLo, CellHi = _cellHi,
                SizeX = _g.SizeX, SizeY = _g.SizeY, SizeZ = _g.SizeZ, VoxelSize = _g.VoxelSize, Water = spans.Water, Rain = spans.Rain,
            }.Schedule(columns.Length, initial ? 64 : 16).Complete();
        }

        public bool FollowGround(NativeArray<int> columns, LiquidSpans spans)
        {
            const int box = LiquidGroundJob.BoxSize;
            const int ms = LiquidField.MaxSpans;
            int bx = (_g.SizeX + box - 1) / box, by = (_g.SizeY + box - 1) / box;
            _groundBoxes.Clear();
            for (var i = 0; i < columns.Length; i++)
            {
                var c = columns[i];
                int n = spans.Count[c];
                _refresh[c] = 1;
                int x = c % _g.SizeX, z = c / _g.SizeX;
                var key = (z / box * bx + x / box) * by;
                for (var k = 0; k < n; k++)
                {
                    var s = c * ms + k;
                    if (_cellLo[s] > 0) _groundBoxes.Add(key + (_cellLo[s] - 1) / box);
                    if (_cellHi[s] < _g.SizeY - 1) _groundBoxes.Add(key + _cellHi[s] / box);
                }
            }

            var any = _groundBoxes.Count > 0;
            if (any)
            {
                _boxes.Clear();
                foreach (var key in _groundBoxes)
                {
                    var xz = key / by;
                    _boxes.Add(new int3(xz % bx * box, key % by * box, xz / bx * box));
                }

                new LiquidGroundJob
                {
                    Boxes = _boxes.AsArray(), Density = _g.NativeDensity, Loose = _g.NativeLoose, Count = spans.Count, Refresh = _refresh,
                    CellLo = _cellLo, CellHi = _cellHi, Depth = spans.Depth, Floor = spans.Floor, Ceil = spans.Ceil,
                    Activity = spans.Activity, Wake = spans.Wake,
                    SizeX = _g.SizeX, SizeY = _g.SizeY, SizeZ = _g.SizeZ, TilesX = spans.TilesX, TileSize = spans.TileSize,
                    VoxelSize = _g.VoxelSize, Detail = _detail,
                }.Schedule(_boxes.Length, 1).Complete();
            }

            for (var i = 0; i < columns.Length; i++) _refresh[columns[i]] = 0;
            return any;
        }

        public void LiquidChanged(NativeArray<int> columns, LiquidSpans spans)
        {
            new LiquidProjectJob
            {
                Columns = columns, Count = spans.Count, Depth = spans.Depth, Type = spans.Type, Mud = spans.Mud, CellLo = _cellLo, CellHi = _cellHi,
                CellType = _g.NativeLiquidType, CellAmount = _g.NativeLiquidAmount,
                SizeX = _g.SizeX, SizeZ = _g.SizeZ, VoxelSize = _g.VoxelSize, Water = spans.Water, Rain = spans.Rain,
            }.Schedule(columns.Length, 32).Complete();
        }

        public void Dispose()
        {
            if (!_turf.IsCreated) return;
            _granular.Dispose(); _turf.Dispose(); _refresh.Dispose(); _cellLo.Dispose(); _cellHi.Dispose(); _boxes.Dispose();
        }
    }

    /// <summary>The liquid over a voxel grid.</summary>
    public static class VoxelLiquid
    {
        /// <param name="flowRates">Per liquid definition (index = type − 1): 1 = water; lower flows more sluggishly.</param>
        /// <param name="granular">Per ground material: soil that soaks liquid in (true) or rock.</param>
        /// <param name="terrainDetail">See <see cref="VoxelLiquidGround"/>.</param>
        public static LiquidField Create(VoxelGrid grid, float[] flowRates, bool[] granular, byte waterType = 0, byte rainType = 0, float terrainDetail = 1f) =>
            new LiquidField(new VoxelLiquidGround(grid, granular, terrainDetail), grid.SizeX, grid.SizeZ, grid.VoxelSize, grid.SizeY * grid.VoxelSize,
                flowRates, waterType, rainType);

        /// <summary>Turf on a column drinks rain: tell the liquid when it is cut or grows back.</summary>
        public static void SetTurf(this LiquidField field, int x, int z, bool intact) => ((VoxelLiquidGround)field.Ground).SetTurf(field, x, z, intact);
    }

    /// <summary>
    /// The spans of the listed columns from the ground's density (where the density crosses the surface in the column
    /// itself, the soil each floor is made of) — and, when the field is being set up, the liquid the grid's cells hold.
    /// </summary>
    [BurstCompile]
    public struct VoxelSpansJob : IJobParallelFor
    {
        [ReadOnly] public NativeArray<int> Columns;
        public bool FromCells;
        [ReadOnly] public NativeArray<byte> Density, Material, Loose, CellType, CellAmount, Granular, Turf;
        [NativeDisableParallelForRestriction] public NativeArray<byte> Count, Type, Kind;
        [NativeDisableParallelForRestriction] public NativeArray<float> Floor, Ceil, Depth, Mud;
        [NativeDisableParallelForRestriction] public NativeArray<short> CellLo, CellHi;
        public int SizeX, SizeY, SizeZ;
        public float VoxelSize;
        public byte Water, Rain;

        private const int MS = LiquidField.MaxSpans;

        public void Execute(int index)
        {
            var c = Columns[index];
            var x = c % SizeX;
            var z = c / SizeX;
            var layer = SizeX * SizeZ;

            var n = 0;
            var y = 0;
            var vs = VoxelSize;
            while (y < SizeY)
            {
                if (Density[(y * SizeZ + z) * SizeX + x] >= VoxelGrid.Iso)
                {
                    y++;
                    continue;
                }

                var a = y;
                while (y < SizeY && Density[(y * SizeZ + z) * SizeX + x] < VoxelGrid.Iso) y++;
                var b = y - 1;
                float floor, ceil;
                if (a == 0) floor = -0.5f * vs;
                else
                {
                    float d0 = Density[((a - 1) * SizeZ + z) * SizeX + x], d1 = Density[(a * SizeZ + z) * SizeX + x];
                    floor = (a - 1 + math.saturate((d0 - VoxelGrid.Iso) / math.max(1f, d0 - d1))) * vs;
                }

                if (b == SizeY - 1) ceil = LiquidMath.Sky;
                else
                {
                    float d0 = Density[(b * SizeZ + z) * SizeX + x], d1 = Density[((b + 1) * SizeZ + z) * SizeX + x];
                    ceil = (b + math.saturate((VoxelGrid.Iso - d0) / math.max(1f, d1 - d0))) * vs;
                }

                if (ceil - floor < 0.02f) continue; // a hairline gap holds nothing

                // More gaps than spans (galleries stacked under one column): the highest gap takes the last span, so the
                // open sky — where rain lands and surface water runs — always has one. What the grid held in the gap it
                // displaces is kept with it.
                var over = n >= MS;
                var s = c * MS + (over ? MS - 1 : n);
                var heldDepth = over && FromCells ? Depth[s] : 0f;
                var heldMud = over ? Mud[s] : 0f;
                var heldType = over ? Type[s] : (byte)0;
                Floor[s] = floor;
                Ceil[s] = ceil;
                CellLo[s] = (short)a;
                CellHi[s] = (short)b;
                Depth[s] = 0f;
                Type[s] = 0;
                Mud[s] = 0f;
                byte kind = 0;
                if (a > 0)
                {
                    var under = ((a - 1) * SizeZ + z) * SizeX + x;
                    if ((Loose[under] & GroundFlags.Loose) != 0) kind = 2;
                    else if (Material[under] < Granular.Length && Granular[Material[under]] != 0)
                        kind = (byte)(Turf[c] != 0 && b == SizeY - 1 ? 3 : 1);
                }

                Kind[s] = kind;

                if (FromCells)
                {
                    var units = 0;
                    var rainUnits = 0;
                    byte type = 0;
                    var best = 0;
                    for (var yy = a; yy <= b; yy++)
                    {
                        var i = (yy * SizeZ + z) * SizeX + x;
                        int u = CellAmount[i];
                        if (u == 0) continue;
                        units += u;
                        var t = CellType[i];
                        if (t == Rain && Rain != 0) rainUnits += u;
                        if (u > best)
                        {
                            best = u;
                            type = t;
                        }
                    }

                    if (units > 0)
                    {
                        Depth[s] = units / (float)VoxelGrid.FullLiquid * vs;
                        var family = LiquidMath.Family(type, Water, Rain);
                        Type[s] = family && Water != 0 ? Water : type;
                        Mud[s] = family ? rainUnits / (float)units : 0f;
                    }

                    if (heldDepth > 0f) Give(s, heldDepth, heldMud, heldType);
                }

                if (!over) n++;
            }

            for (var k = n; k < MS; k++)
            {
                var s = c * MS + k;
                Depth[s] = 0f;
                Type[s] = 0;
            }

            Count[c] = (byte)n;
        }

        /// <summary>Adds liquid to a span, mixing its mud in.</summary>
        private void Give(int s, float depth, float mud, byte type)
        {
            var old = Depth[s];
            Mud[s] = old + depth > 0f ? (Mud[s] * old + mud * depth) / (old + depth) : mud;
            Depth[s] = old + depth;
            if (Type[s] == 0) Type[s] = type;
        }
    }

    /// <summary>
    /// The liquid stands on the ground that is drawn. The spans' floors and ceilings from <see cref="VoxelSpansJob"/>
    /// are where the density crosses the surface in the column itself; the terrain mesh is that surface relaxed over its
    /// neighbours (<see cref="SurfaceRelax"/>) with small relief on top (<see cref="TerrainDetail"/>) — up to 40 cm away on
    /// cut ground, where a ramp of 0.5 m steps is drawn as a smooth slope. A film a centimetre deep on the stepped floor
    /// showed as chevrons floating over, or cut off by, the slope. This job replaces the heights of the flagged columns'
    /// spans by the mesh's own height over the column centre (the quad the meshers draw around that vertical edge).
    /// One job index per 16³ box of cells; a box handles the span edges whose cell row lies in it.
    /// </summary>
    [BurstCompile]
    public struct LiquidGroundJob : IJobParallelFor
    {
        public const int BoxSize = 16;

        [ReadOnly] public NativeArray<int3> Boxes;
        [ReadOnly] public NativeArray<byte> Density, Loose, Count, Refresh;
        [ReadOnly] public NativeArray<short> CellLo, CellHi;
        [ReadOnly] public NativeArray<float> Depth;
        [NativeDisableParallelForRestriction] public NativeArray<float> Floor, Ceil, Activity;
        [NativeDisableParallelForRestriction] public NativeArray<byte> Wake;
        public int SizeX, SizeY, SizeZ, TilesX, TileSize;
        public float VoxelSize, Detail;

        private const int MS = LiquidField.MaxSpans;
        // Relaxed vertices are fetched for the box and one cell around it (a column's point may lie on a neighbour's quad).
        private const int Fetch = BoxSize + 2;
        private const int Span = Fetch + 1;

        public void Execute(int index)
        {
            var c0 = Boxes[index];
            var relaxed = new NativeArray<float4>(Span * Span * Span, Allocator.Temp);
            SurfaceRelax.Vertices(Density, SizeX, SizeY, SizeZ, c0 - 1, Fetch, relaxed);
            int x1 = math.min(c0.x + BoxSize, SizeX), z1 = math.min(c0.z + BoxSize, SizeZ);
            for (var z = math.max(c0.z, 0); z < z1; z++)
            for (var x = math.max(c0.x, 0); x < x1; x++)
            {
                var col = z * SizeX + x;
                if (Refresh[col] == 0) continue;
                int n = Count[col];
                var moved = 0f;
                for (var k = 0; k < n; k++)
                {
                    var s = col * MS + k;
                    int lo = CellLo[s], hi = CellHi[s];
                    // Floor: the surface between the solid cell lo − 1 and the open cell lo. Ceiling: between hi and hi + 1.
                    if (lo > 0 && lo - 1 >= c0.y && lo - 1 < c0.y + BoxSize && Height(relaxed, c0, x, lo - 1, z, true, out var f)
                        && f * VoxelSize < Ceil[s] - LiquidMath.MinWindow)
                    {
                        if (Depth[s] > 0f) moved = math.max(moved, math.abs(Floor[s] - f * VoxelSize));
                        Floor[s] = f * VoxelSize;
                    }

                    if (hi < SizeY - 1 && hi >= c0.y && hi < c0.y + BoxSize && Height(relaxed, c0, x, hi, z, false, out var c)
                        && c * VoxelSize > Floor[s] + LiquidMath.MinWindow)
                        Ceil[s] = c * VoxelSize;
                }

                // Ground that shifted under liquid moved its surface: the tile wakes and re-meshes.
                if (moved < 1e-4f) continue;
                Activity[col] = math.max(Activity[col], moved);
                Wake[z / TileSize * TilesX + x / TileSize] = 1;
            }

            relaxed.Dispose();
        }

        private bool Solid(int x, int y, int z) => Density[(y * SizeZ + z) * SizeX + x] >= VoxelGrid.Iso;

        /// <summary>
        /// Height (voxels) of the mesh over the centre of column (x, z) at the surface between cell rows y and y + 1: a
        /// floor (facing up) or a ceiling.
        /// </summary>
        private bool Height(NativeArray<float4> relaxed, int3 c0, int x, int y, int z, bool floor, out float h)
        {
            h = 0f;
            if (x < 1 || z < 1 || x > SizeX - 2 || z > SizeZ - 2 || y < 0 || y > SizeY - 2) return false;
            // The quad the meshers draw around that vertical edge joins the cells (x−1, z−1), (x−1, z), (x, z), (x, z−1) of row y.
            if (!Vertex(relaxed, c0, new int3(x - 1, y, z - 1), out var a) || !Vertex(relaxed, c0, new int3(x - 1, y, z), out var b)
                || !Vertex(relaxed, c0, new int3(x, y, z), out var c) || !Vertex(relaxed, c0, new int3(x, y, z - 1), out var d))
                return false;
            var cut = TerrainSurface.Cut(a, b, c, d, new int3(x - 1, y, z - 1), new int3(x - 1, y, z), new int3(x, y, z), new int3(x, y, z - 1), 1);
            if (TerrainSurface.Over(a, b, c, d, cut, x, z, out h)) return true;

            // Relaxation and relief slid that quad off the point (next to a wall, on a steep bank): the point lies under a
            // neighbouring quad. Of the faces around that look the right way, the one nearest in height is the surface.
            var ac = c.xz - a.xz;
            var guess = math.lerp(a.y, c.y, math.saturate(math.dot(new float2(x, z) - a.xz, ac) / math.max(math.lengthsq(ac), 1e-9f)));
            var best = float.NaN;
            for (var ey = y - 1; ey <= y + 2; ey++)
            for (var ez = z - 1; ez <= z + 1; ez++)
            for (var ex = x - 1; ex <= x + 1; ex++)
            {
                if (ex < 1 || ez < 1 || ey < 1 || ex > SizeX - 2 || ez > SizeZ - 2 || ey > SizeY - 2) continue;
                var s0 = Solid(ex, ey, ez);
                // Edge +x: cells (ex, ey−1, ez−1), (ex, ey, ez−1), (ex, ey, ez), (ex, ey−1, ez).
                if (s0 != Solid(ex + 1, ey, ez))
                    Try(relaxed, c0, new int3(ex, ey - 1, ez - 1), new int3(ex, ey, ez - 1), new int3(ex, ey, ez), new int3(ex, ey - 1, ez), 0, s0, floor, x, z, guess, ref best);
                // Edge +y: cells (ex−1, ey, ez−1), (ex−1, ey, ez), (ex, ey, ez), (ex, ey, ez−1).
                if (s0 != Solid(ex, ey + 1, ez))
                    Try(relaxed, c0, new int3(ex - 1, ey, ez - 1), new int3(ex - 1, ey, ez), new int3(ex, ey, ez), new int3(ex, ey, ez - 1), 1, s0, floor, x, z, guess, ref best);
                // Edge +z: cells (ex−1, ey−1, ez), (ex, ey−1, ez), (ex, ey, ez), (ex−1, ey, ez).
                if (s0 != Solid(ex, ey, ez + 1))
                    Try(relaxed, c0, new int3(ex - 1, ey - 1, ez), new int3(ex, ey - 1, ez), new int3(ex, ey, ez), new int3(ex - 1, ey, ez), 2, s0, floor, x, z, guess, ref best);
            }

            h = math.isnan(best) ? guess : best;
            return true;
        }

        /// <summary>
        /// One mesh quad round an edge along <paramref name="axis"/> (in the meshers' cell order, cut as they cut it;
        /// <paramref name="lowerSolid"/> picks its winding) as a candidate surface over (x, z).
        /// </summary>
        private void Try(NativeArray<float4> relaxed, int3 c0, int3 ca, int3 cb, int3 cc, int3 cd, int axis, bool lowerSolid, bool floor,
            int x, int z, float guess, ref float best)
        {
            if (!Vertex(relaxed, c0, ca, out var a) || !Vertex(relaxed, c0, cb, out var b) || !Vertex(relaxed, c0, cc, out var c)
                || !Vertex(relaxed, c0, cd, out var d))
                return;
            if ((TerrainSurface.Cut(a, b, c, d, ca, cb, cc, cd, axis) & VoxelGrid.QuadOtherDiagonal) != 0)
            {
                Face(a, b, d, lowerSolid, floor, x, z, guess, ref best);
                Face(b, c, d, lowerSolid, floor, x, z, guess, ref best);
            }
            else
            {
                Face(a, b, c, lowerSolid, floor, x, z, guess, ref best);
                Face(a, c, d, lowerSolid, floor, x, z, guess, ref best);
            }
        }

        private static void Face(float3 a, float3 b, float3 c, bool lowerSolid, bool floor, int x, int z, float guess, ref float best)
        {
            // The meshers wind a-b-c when the lower end of the edge is solid, a-c-b otherwise; the face looks along that normal.
            var up = math.cross(b - a, c - a).y * (lowerSolid ? 1f : -1f);
            if (floor ? up <= 1e-6f : up >= -1e-6f) return;
            if (!TerrainSurface.InTriangle(a, b, c, x, z, out var h)) return;
            if (math.isnan(best) || math.abs(h - guess) < math.abs(best - guess)) best = h;
        }

        private bool Vertex(NativeArray<float4> relaxed, int3 c0, int3 cell, out float3 p)
        {
            p = float3.zero;
            var l = cell - c0 + 2; // the fetched cells start two before the box
            if (math.any(l < 0) || math.any(l >= Span)) return false;
            var r = relaxed[(l.y * Span + l.z) * Span + l.x];
            if (r.w <= 0f) return false;
            p = TerrainSurface.Vertex(Density, Loose, SizeX, SizeY, SizeZ, cell, r, Detail);
            return true;
        }
    }

    /// <summary>Writes the listed columns' liquid back into the grid's cells (filled from each span's lowest open cell up).</summary>
    [BurstCompile]
    public struct LiquidProjectJob : IJobParallelFor
    {
        [ReadOnly] public NativeArray<int> Columns;
        [ReadOnly] public NativeArray<byte> Count, Type;
        [ReadOnly] public NativeArray<float> Depth, Mud;
        [ReadOnly] public NativeArray<short> CellLo, CellHi;
        [NativeDisableParallelForRestriction] public NativeArray<byte> CellType, CellAmount;
        public int SizeX, SizeZ;
        public float VoxelSize;
        public byte Water, Rain;

        private const int MS = LiquidField.MaxSpans;

        public void Execute(int index)
        {
            var c = Columns[index];
            var x = c % SizeX;
            var z = c / SizeX;
            int n = Count[c];
            for (var k = 0; k < n; k++)
            {
                var s = c * MS + k;
                var units = (int)math.round(Depth[s] / VoxelSize * VoxelGrid.FullLiquid);
                var t = Type[s];
                if (t == Water && Rain != 0 && Mud[s] > 0.5f) t = Rain;
                for (int y = CellLo[s]; y <= CellHi[s]; y++)
                {
                    var i = (y * SizeZ + z) * SizeX + x;
                    var u = math.min(units, VoxelGrid.FullLiquid);
                    units -= u;
                    CellAmount[i] = (byte)u;
                    CellType[i] = u > 0 ? t : (byte)0;
                }
            }
        }
    }
}
