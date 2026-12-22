using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace Loam
{
    /// <summary>
    /// The small relief a kind of ground shows where it was dug (metres): only drawn, by <see cref="TerrainRefineJob"/> —
    /// never in the voxels, the collider or what the grains lie on. All zero: smooth ground.
    /// </summary>
    [System.Serializable]
    public struct GroundRelief
    {
        /// <summary>Soft lumps (soil, spoil): how high, and how many to a metre.</summary>
        public float Lumps, LumpsPerMeter;
        /// <summary>Flat facets meeting in edges (clay, rock): how deep, and how many to a metre.</summary>
        public float Facets, FacetsPerMeter;
        /// <summary>How much smaller breakage lies over it (0..1).</summary>
        public float Broken;
        /// <summary>How flat its beds are: 0 the same every way, 1 facets half as high as they are wide.</summary>
        public float Bedded;

        public static GroundRelief Soil => new GroundRelief { Lumps = 0.034f, LumpsPerMeter = 1.7f, Broken = 0.41f };
        public static GroundRelief Clay => new GroundRelief { Facets = 0.075f, FacetsPerMeter = 1.1f, Bedded = 0.7f };
        public static GroundRelief Rock => new GroundRelief { Facets = 0.11f, FacetsPerMeter = 1.5f, Broken = 0.25f };
        /// <summary>Poured or slid ground, whatever it is of.</summary>
        public static GroundRelief Spoil => new GroundRelief { Lumps = 0.04f, LumpsPerMeter = 1.9f, Broken = 0.3f };
    }

    /// <summary>
    /// The ground as the eye sees it, made from the ground as bodies touch it. <see cref="SurfaceNetsJob"/> draws one
    /// vertex a cell: faces half a metre wide, whose straight edges show in every silhouette and shadow, lit by the
    /// density's gradient, which is not the shape drawn. This job reads those meshes and writes finer ones to draw:
    ///   • lit by the normals of the drawn faces themselves;
    ///   • dug ground split <see cref="Levels"/> × as fine, along the curve its corners' normals give (a PN triangle);
    ///   • roughened by what the ground is made of (<see cref="GroundRelief"/>).
    /// The collider, the grains and all that asks where the ground is keep the coarse mesh; the drawn one never leaves it by
    /// more than <see cref="MostOff"/>. Ground never touched (<see cref="Intact"/>) is not split at all.
    ///
    /// No cracks: all is worked out in the grid's space from the ends of an edge alone, so the two chunks that share an
    /// edge get the same points to the last bit; where their levels differ, both draw the edge at the lower one (the
    /// finer side's spare points fall together with their neighbours and their faces vanish).
    ///
    /// The vertex colour's g and b carry the normal before the relief (<see cref="TerrainEase.PackNormal"/>): the one to pick
    /// a photo's projection by — by the faces, stones were cut off along the triangles' edges.
    /// </summary>
    [BurstCompile]
    public struct TerrainRefineJob : IJobParallelFor
    {
        /// <summary>The farthest the curve bows from the coarse face, and the highest the relief (m).</summary>
        public const float MostBow = 0.06f, MostRelief = 0.05f;
        // (Both before they are drawn in together: see Near.)
        /// <summary>The farthest the drawn ground is from the coarse mesh (m).</summary>
        public const float MostOff = 0.03f;

        [ReadOnly] public Mesh.MeshDataArray Input;
        public Mesh.MeshDataArray Output;
        /// <summary>First cell of each chunk of the batch.</summary>
        [ReadOnly] public NativeArray<int3> ChunkOrigins;
        /// <summary><see cref="VoxelGrid.NativeVertex"/>, as the coarse meshes were just drawn.</summary>
        [ReadOnly] public NativeArray<int> Vertex;
        /// <summary>Per column (z * SizeX + x): 1 where the ground's surface was never touched.</summary>
        [ReadOnly] public NativeArray<byte> Intact;
        /// <summary>Per column: how high (cells) the untouched surface is. Ground well under it was dug, whatever grows over it.</summary>
        [ReadOnly] public NativeArray<float> Surface;
        /// <summary>Per chunk of the whole world ((y * ChunksZ + z) * ChunksX + x): 1, 2 or 4 — how fine its dug ground is split.</summary>
        [ReadOnly] public NativeArray<byte> Levels;
        [ReadOnly] internal NativeArray<uint> ReliefPoints;
        [ReadOnly] internal NativeArray<int> BlockOf;
        /// <summary>The relief of the 8 materials (the weights' layers), and last of loose ground.</summary>
        public ReliefTable Reliefs
        {
            set
            {
                ReliefPoints = value.Points;
                BlockOf = value.BlockOf;
            }
        }

        public int SizeX, SizeY, SizeZ, ChunkSize, ChunksX, ChunksY, ChunksZ;
        public float VoxelSize;
        /// <summary>How strong the relief is (1 as given, 0 none).</summary>
        public float Relief;
        [NativeDisableParallelForRestriction] public NativeArray<float3x2> Bounds;
        /// <summary>1 where the chunk holds dug ground: only then does its level change what it draws.</summary>
        [NativeDisableParallelForRestriction] public NativeArray<byte> Dug;

        private int Idx(int3 c) => (c.y * SizeZ + c.z) * SizeX + c.x;

        private bool Has(int3 c) => math.all(c >= 0) && c.x < SizeX && c.y < SizeY && c.z < SizeZ && Vertex[Idx(c)] != VoxelGrid.NoVertex;

        private float3 At(int3 c) => VoxelGrid.UnpackVertex(Vertex[Idx(c)], c.x, c.y, c.z);

        /// <summary>The area-weighted normal of the faces drawn round the vertex of a cell, from the grid's own record of them.</summary>
        private float3 Smooth(int3 c, float3 fallback)
        {
            var sum = float3.zero;
            for (var axis = 0; axis < 3; axis++)
            {
                int u = (axis + 1) % 3, w = (axis + 2) % 3;
                for (var k = 0; k < 4; k++)
                {
                    var p = c;
                    p[u] += k & 1;
                    p[w] += k >> 1;
                    if (math.any(p < 0) || p.x >= SizeX || p.y >= SizeY || p.z >= SizeZ) continue;
                    var v = Vertex[Idx(p)];
                    if ((v & (VoxelGrid.EdgeX << axis)) == 0) continue;
                    // The four cells round the edge that starts at sample p along the axis.
                    int3 a = p, b = p, d = p;
                    a[u] -= 1; a[w] -= 1;
                    b[w] -= 1;
                    d[u] -= 1;
                    if (!Has(a) || !Has(b) || !Has(p) || !Has(d)) continue;
                    var n = math.cross(At(p) - At(a), At(d) - At(b));
                    sum += (v & VoxelGrid.CornerSolid) != 0 ? n : -n;
                }
            }

            if (math.lengthsq(sum) < 1e-8f) return fallback;
            sum = math.normalize(sum);
            var along = math.dot(sum, fallback);
            return along > 0.2f ? sum : math.normalizesafe(math.lerp(fallback, sum, math.saturate(along * 5f)), fallback);
        }

        public void Execute(int index)
        {
            var md = Input[index];
            var output = Output[index];
            var n = md.vertexCount;
            var first = ChunkOrigins[index];
            var origin = (float3)first * VoxelSize;
            var verts = new NativeList<TerrainVertex>(n * 2 + 16, Allocator.Temp);
            var bows = new NativeList<float3>(n * 2 + 16, Allocator.Temp); // (how far each lies off its coarse face)
            var eases = new NativeList<TerrainEaseVertex>(n * 2 + 16, Allocator.Temp);
            var tris = new NativeList<int>(n * 8 + 16, Allocator.Temp);
            byte anyDug = 0;
            if (n > 0)
            {
                verts.AddRange(md.GetVertexData<TerrainVertex>());
                eases.AddRange(md.GetVertexData<TerrainEaseVertex>(1));
                var coarse = md.GetIndexData<int>();
                var dug = new NativeArray<float>(n, Allocator.Temp);
                var sides = new NativeArray<byte>(n, Allocator.Temp);
                anyDug = Corners(verts, eases, dug, sides, first, origin);
                var level = (int)Levels[ChunkOf(first)];
                if (level <= 1 || anyDug == 0) tris.AddRange(coarse);
                else
                {
                    bows.Resize(n, NativeArrayOptions.ClearMemory);
                    Split(coarse, verts, eases, bows, tris, dug, sides, first / ChunkSize, level);
                }

                // (Points on an edge are worked out from its two ends in the grid's space, the relief from where they are.)
                for (var i = 0; i < verts.Length; i++)
                {
                    var v = verts[i];
                    var e = eases[i];
                    var o = TerrainEase.PackNormal(v.Normal);
                    v.Color.g = (byte)math.round(o.x * 255f);
                    v.Color.b = (byte)math.round(o.y * 255f);
                    if (anyDug != 0)
                    {
                        var bow = i < bows.Length ? bows[i] : float3.zero;
                        var off = bow;
                        if (Relief > 0f) off += Rough(ref v, ref e);
                        off = Near(off) - bow;
                        v.Position += off;
                        e.From.xyz += off;
                    }

                    v.Position -= origin;
                    e.From.xyz -= origin;
                    verts[i] = v;
                    eases[i] = e;
                }
            }

            Dug[index] = anyDug;

            var attrs = new NativeArray<VertexAttributeDescriptor>(9, Allocator.Temp);
            attrs[0] = new VertexAttributeDescriptor(VertexAttribute.Position, VertexAttributeFormat.Float32, 3);
            attrs[1] = new VertexAttributeDescriptor(VertexAttribute.Normal, VertexAttributeFormat.Float32, 3);
            attrs[2] = new VertexAttributeDescriptor(VertexAttribute.Color, VertexAttributeFormat.UNorm8, 4);
            attrs[3] = new VertexAttributeDescriptor(VertexAttribute.TexCoord0, VertexAttributeFormat.Float32, 4);
            attrs[4] = new VertexAttributeDescriptor(VertexAttribute.TexCoord1, VertexAttributeFormat.Float32, 4);
            attrs[5] = new VertexAttributeDescriptor(VertexAttribute.TexCoord2, VertexAttributeFormat.Float32, 4, 1);
            attrs[6] = new VertexAttributeDescriptor(VertexAttribute.TexCoord3, VertexAttributeFormat.Float32, 4, 1);
            attrs[7] = new VertexAttributeDescriptor(VertexAttribute.TexCoord4, VertexAttributeFormat.Float32, 4, 1);
            attrs[8] = new VertexAttributeDescriptor(VertexAttribute.TexCoord5, VertexAttributeFormat.Float32, 4, 1);
            output.SetVertexBufferParams(verts.Length, attrs);
            output.SetIndexBufferParams(tris.Length, IndexFormat.UInt32);
            var lo = float3.zero;
            var hi = float3.zero;
            if (verts.Length > 0)
            {
                output.GetVertexData<TerrainVertex>().CopyFrom(verts.AsArray());
                output.GetVertexData<TerrainEaseVertex>(1).CopyFrom(eases.AsArray());
                output.GetIndexData<int>().CopyFrom(tris.AsArray());
                lo = float.MaxValue;
                hi = float.MinValue;
                for (var i = 0; i < verts.Length; i++)
                {
                    lo = math.min(lo, verts[i].Position);
                    hi = math.max(hi, verts[i].Position);
                }
            }

            output.subMeshCount = 1;
            output.SetSubMesh(0, new SubMeshDescriptor(0, tris.Length) { bounds = new Bounds((lo + hi) * 0.5f, hi - lo), vertexCount = verts.Length },
                MeshUpdateFlags.DontValidateIndices | MeshUpdateFlags.DontNotifyMeshUsers | MeshUpdateFlags.DontRecalculateBounds);
            Bounds[index] = new float3x2(lo, hi);
        }

        private int ChunkOf(int3 cell)
        {
            var c = cell / ChunkSize;
            return (c.y * ChunksZ + c.z) * ChunksX + c.x;
        }

        /// <summary>
        /// The coarse vertices, moved to the grid's space and lit by their faces; for each, how much of it is dug and which
        /// of the chunk's sides it lies on (bits 0–2: the cells before it, 3–5: its last). They come in the mesher's order.
        /// </summary>
        private byte Corners(NativeList<TerrainVertex> verts, NativeList<TerrainEaseVertex> eases, NativeArray<float> dug, NativeArray<byte> sides, int3 first, float3 origin)
        {
            var at = 0;
            var n = verts.Length;
            byte any = 0;
            for (var y = first.y - 1; y < first.y + ChunkSize && y <= SizeY - 2; y++)
            for (var z = first.z - 1; z < first.z + ChunkSize && z <= SizeZ - 2; z++)
            for (var x = first.x - 1; x < first.x + ChunkSize && x <= SizeX - 2; x++)
            {
                var c = new int3(x, y, z);
                if (at >= n || !Has(c)) continue;
                var side = (x < first.x ? 1 : 0) | (y < first.y ? 2 : 0) | (z < first.z ? 4 : 0)
                           | (x == first.x + ChunkSize - 1 ? 8 : 0) | (y == first.y + ChunkSize - 1 ? 16 : 0) | (z == first.z + ChunkSize - 1 ? 32 : 0);
                var normal = Smooth(c, verts[at].Normal);
                // (At the world's rim a second vertex of the cell hangs the ground's skirt.)
                var copies = SurfaceRelax.BorderFlange(x, z, SizeX, SizeZ).y != 0f ? 2 : 1;
                for (var k = 0; k < copies && at < n; k++, at++)
                {
                    var v = verts[at];
                    var e = eases[at];
                    v.Normal = normal;
                    v.Position += origin; // (exact: the mesher took the origin off the same number)
                    e.From.xyz += origin;
                    e.Look.Look.zw = TerrainEase.PackNormal(normal);
                    verts[at] = v;
                    eases[at] = e;
                    sides[at] = (byte)side;
                    dug[at] = DugAt(v.Position);
                    if (dug[at] > 0f) any = 1;
                }
            }

            return any;
        }

        /// <summary>
        /// How fine an edge is drawn: not split where neither end was dug, else at the lowest level of the chunks that draw
        /// it — a chunk draws the cells before it too, so an edge lying wholly on a side is its neighbour's as well.
        /// </summary>
        private int EdgeLevel(int a, int b, NativeArray<float> dug, NativeArray<byte> sides, int3 chunk, int level)
        {
            if (dug[a] <= 0f && dug[b] <= 0f) return 1;
            int side = sides[a] & sides[b];
            if (side == 0) return level;
            var lo = chunk - new int3(side & 1, (side >> 1) & 1, (side >> 2) & 1);
            var hi = chunk + new int3((side >> 3) & 1, (side >> 4) & 1, (side >> 5) & 1);
            lo = math.max(lo, 0);
            hi = math.min(hi, new int3(ChunksX, ChunksY, ChunksZ) - 1);
            for (var y = lo.y; y <= hi.y; y++)
            for (var z = lo.z; z <= hi.z; z++)
            for (var x = lo.x; x <= hi.x; x++) level = math.min(level, Levels[(y * ChunksZ + z) * ChunksX + x]);
            return math.max(level, 1);
        }

        private void Split(NativeArray<int> coarse, NativeList<TerrainVertex> verts, NativeList<TerrainEaseVertex> eases, NativeList<float3> bows, NativeList<int> tris,
            NativeArray<float> dug, NativeArray<byte> sides, int3 chunk, int level)
        {
            var edges = new EdgeList(verts.Length);
            var stride = level + 1;
            var grid = new NativeArray<int>(stride * stride, Allocator.Temp);
            for (var t = 0; t + 2 < coarse.Length; t += 3)
            {
                int i0 = coarse[t], i1 = coarse[t + 1], i2 = coarse[t + 2];
                int e01 = EdgeLevel(i0, i1, dug, sides, chunk, level), e12 = EdgeLevel(i1, i2, dug, sides, chunk, level), e02 = EdgeLevel(i0, i2, dug, sides, chunk, level);
                if (e01 == 1 && e12 == 1 && e02 == 1)
                {
                    tris.Add(i0); tris.Add(i1); tris.Add(i2);
                    continue;
                }

                for (var i = 0; i <= level; i++)
                for (var j = 0; j <= level - i; j++)
                {
                    var k = level - i - j; // weights: k of 0, i of 1, j of 2
                    int id;
                    if (j == 0) id = OnEdge(ref edges, verts, eases, bows, i0, i1, i, level, e01);
                    else if (k == 0) id = OnEdge(ref edges, verts, eases, bows, i1, i2, j, level, e12);
                    else if (i == 0) id = OnEdge(ref edges, verts, eases, bows, i0, i2, j, level, e02);
                    else
                    {
                        id = verts.Length;
                        Inside(verts, eases, bows, i0, i1, i2, new float3(k, i, j) / level);
                    }

                    grid[i * stride + j] = id;
                }

                for (var i = 0; i < level; i++)
                for (var j = 0; j < level - i; j++)
                {
                    int a = grid[i * stride + j], b = grid[(i + 1) * stride + j], c = grid[i * stride + j + 1];
                    if (a != b && b != c && a != c)
                    {
                        tris.Add(a); tris.Add(b); tris.Add(c);
                    }

                    if (j >= level - i - 1) continue;
                    var d = grid[(i + 1) * stride + j + 1];
                    if (b == d || d == c || b == c) continue;
                    tris.Add(b); tris.Add(d); tris.Add(c);
                }
            }
        }

        /// <summary>The edges split so far, each under its first end: the points on it begin at Points.</summary>
        private struct EdgeList
        {
            private NativeArray<int> _first;
            private NativeList<int3> _edges; // the other end, the first point, the next edge of the same first end

            public EdgeList(int vertices)
            {
                _first = new NativeArray<int>(vertices, Allocator.Temp);
                _edges = new NativeList<int3>(vertices * 3, Allocator.Temp);
            }

            public bool Find(int a, int b, out int points)
            {
                for (var e = _first[a]; e > 0; e = _edges[e - 1].z)
                {
                    points = _edges[e - 1].y;
                    if (_edges[e - 1].x == b) return true;
                }

                points = 0;
                return false;
            }

            public void Add(int a, int b, int points)
            {
                _edges.Add(new int3(b, points, _first[a]));
                _first[a] = _edges.Length;
            }
        }

        /// <summary>
        /// The vertex at step <paramref name="k"/> of <paramref name="level"/> from a to b, the edge itself drawn in
        /// <paramref name="drawn"/> steps: a point it does not draw is the nearest one it does.
        /// </summary>
        private static int OnEdge(ref EdgeList edges, NativeList<TerrainVertex> verts, NativeList<TerrainEaseVertex> eases, NativeList<float3> bows, int a, int b, int k, int level, int drawn)
        {
            if (a > b)
            {
                (a, b) = (b, a);
                k = level - k;
            }

            k = (k * drawn * 2 + level) / (level * 2);
            if (k <= 0) return a;
            if (k >= drawn) return b;
            if (!edges.Find(a, b, out var firstOf))
            {
                firstOf = verts.Length;
                edges.Add(a, b, firstOf);
                for (var i = 1; i < drawn; i++)
                {
                    var t = (float)i / drawn;
                    Mix(verts, eases, bows, a, b, a, new float3(1f - t, t, 0f), Curve(verts[a], verts[b], t));
                }
            }

            return firstOf + k - 1;
        }

        /// <summary>How far the curve between two vertices leaves their chord at t.</summary>
        private static float3 Curve(in TerrainVertex a, in TerrainVertex b, float t)
        {
            var d = b.Position - a.Position;
            var wa = math.dot(d, a.Normal) * a.Normal; // the first control point's way off the chord: −wa / 3
            var wb = math.dot(d, b.Normal) * b.Normal; // the second's: +wb / 3
            var s = 1f - t;
            return Held(-wa * (s * s * t) + wb * (s * t * t));
        }

        /// <summary>
        /// The curve and the relief together, never farther than <see cref="MostOff"/> from the coarse face: what is seen is
        /// what the robot stands on and the clods lie on. Drawn in smoothly — cut off at 3 cm, lumps would have flat tops.
        /// </summary>
        private static float3 Near(float3 off) => off * (MostOff / math.sqrt(MostOff * MostOff + math.lengthsq(off)));

        private static float3 Held(float3 v)
        {
            var l = math.length(v);
            return l > MostBow ? v * (MostBow / l) : v;
        }

        private static void Inside(NativeList<TerrainVertex> verts, NativeList<TerrainEaseVertex> eases, NativeList<float3> bows, int i0, int i1, int i2, float3 w)
        {
            TerrainVertex a = verts[i0], b = verts[i1], c = verts[i2];
            // PN triangle: the six edge control points' way off the plane, and the middle one (3/2 of their mean, the plane as the base).
            float3 Off(in TerrainVertex p, in TerrainVertex q) => -math.dot(q.Position - p.Position, p.Normal) * p.Normal / 3f;
            float3 ab = Off(a, b), ba = Off(b, a), bc = Off(b, c), cb = Off(c, b), ca = Off(c, a), ac = Off(a, c);
            var mid = (ab + ba + bc + cb + ca + ac) / 6f * 1.5f;
            float s = w.x, t = w.y, r = w.z;
            var off = 3f * (s * s * t * ab + s * t * t * ba + t * t * r * bc + t * r * r * cb + r * r * s * ca + s * s * r * ac) + 6f * s * t * r * mid;
            Mix(verts, eases, bows, i0, i1, i2, w, Held(off));
        }

        private static void Mix(NativeList<TerrainVertex> verts, NativeList<TerrainEaseVertex> eases, NativeList<float3> bows, int i0, int i1, int i2, float3 w, float3 off)
        {
            TerrainVertex a = verts[i0], b = verts[i1], c = verts[i2];
            bows.Add(off);
            TerrainEaseVertex ea = eases[i0], eb = eases[i1], ec = eases[i2];
            verts.Add(new TerrainVertex
            {
                Position = a.Position * w.x + b.Position * w.y + c.Position * w.z + off,
                Normal = math.normalizesafe(a.Normal * w.x + b.Normal * w.y + c.Normal * w.z, a.Normal),
                Color = Mix(a.Color, b.Color, c.Color, w),
                WeightsA = a.WeightsA * w.x + b.WeightsA * w.y + c.WeightsA * w.z,
                WeightsB = a.WeightsB * w.x + b.WeightsB * w.y + c.WeightsB * w.z,
            });
            eases.Add(new TerrainEaseVertex
            {
                From = new float4(ea.From.xyz * w.x + eb.From.xyz * w.y + ec.From.xyz * w.z + off, math.max(ea.From.w, math.max(eb.From.w, ec.From.w))),
                Look = new TerrainLook
                {
                    Look = ea.Look.Look * w.x + eb.Look.Look * w.y + ec.Look.Look * w.z,
                    WeightsA = ea.Look.WeightsA * w.x + eb.Look.WeightsA * w.y + ec.Look.WeightsA * w.z,
                    WeightsB = ea.Look.WeightsB * w.x + eb.Look.WeightsB * w.y + ec.Look.WeightsB * w.z,
                },
            });
        }

        private static Color32 Mix(Color32 a, Color32 b, Color32 c, float3 w) => new Color32(
            (byte)(a.r * w.x + b.r * w.y + c.r * w.z + 0.5f), (byte)(a.g * w.x + b.g * w.y + c.g * w.z + 0.5f),
            (byte)(a.b * w.x + b.b * w.y + c.b * w.z + 0.5f), (byte)(a.a * w.x + b.a * w.y + c.a * w.z + 0.5f));

        // ---------------------------------------------------------------- the relief

        private float Column(int x, int z) => Intact[math.clamp(z, 0, SizeZ - 1) * SizeX + math.clamp(x, 0, SizeX - 1)];

        /// <summary>How much the ground at a point (grid space, metres) was dug: 0 the untouched surface … 1.</summary>
        private float DugAt(float3 p)
        {
            var g = p / VoxelSize;
            var c = (int2)math.floor(g.xz);
            var f = g.xz - c;
            var k = math.lerp(math.lerp(Column(c.x, c.y), Column(c.x + 1, c.y), f.x), math.lerp(Column(c.x, c.y + 1), Column(c.x + 1, c.y + 1), f.x), f.y);
            var top = Surface[math.clamp((int)math.round(g.z), 0, SizeZ - 1) * SizeX + math.clamp((int)math.round(g.x), 0, SizeX - 1)] * VoxelSize;
            return math.max(1f - math.smoothstep(0.3f, 0.9f, k), math.smoothstep(0.6f, 1.1f, top - p.y));
        }

        /// <summary>Leans a vertex's light with the relief, and says how far the relief stands off there.</summary>
        private float3 Rough(ref TerrainVertex v, ref TerrainEaseVertex e)
        {
            var p = v.Position;
            var dug = DugAt(p) * Relief;
            if (dug <= 0.001f) return float3.zero;
            var loose = v.Color.a / 255f;
            var r = Relieved(p, v, loose);
            var h = r.w;
            var grad = r.xyz;
            grad -= v.Normal * math.dot(grad, v.Normal);
            var off = v.Normal * math.clamp(h * dug, -MostRelief, MostRelief);
            v.Normal = math.normalizesafe(v.Normal - grad * dug, v.Normal);
            e.Look.Look.zw = TerrainEase.PackNormal(v.Normal);
            return off;
        }

        /// <summary>The slope (xyz) and the height (w) of the relief at a point, of the grounds it is made of.</summary>
        private float4 Relieved(float3 p, in TerrainVertex v, float loose)
        {
            var sum = float4.zero;
            if (loose > 0.01f && BlockOf[8] >= 0) sum += loose * ReliefTable.Sample(ReliefPoints, BlockOf[8], p);
            if (loose < 0.99f)
            {
                for (var i = 0; i < 8; i++)
                {
                    var w = (i < 4 ? v.WeightsA[i] : v.WeightsB[i - 4]) * (1f - loose);
                    if (w > 0.01f && BlockOf[i] >= 0) sum += w * ReliefTable.Sample(ReliefPoints, BlockOf[i], p);
                }
            }

            return sum;
        }
    }
}
