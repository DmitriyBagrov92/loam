using System;
using System.Collections.Generic;
using Loam;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>A face of the drawn ground, in the grid's space (m): its corners, their light, and where each comes from.</summary>
    internal struct Face
    {
        public Vector3 A, B, C, Na, Nb, Nc;
        public Vector3 FromA, FromB, FromC;
        public Vector3 Cross => Vector3.Cross(B - A, C - A);
        public Vector3 Middle => (A + B + C) / 3f;
    }

    /// <summary>
    /// A small world and what a host draws of it, for the tests of the ground that is drawn (<see cref="TerrainRefineJob"/>): dug as the test likes, drawn anew as
    /// a whole or only in the chunks a change reaches, and looked at along lines of sight, at any moment on the way to its new shape.
    /// </summary>
    internal sealed class DrawnWorld : IDisposable
    {
        public const int Size = 48, Chunk = 16, Chunks = 3, All = Chunks * Chunks * Chunks;
        public const float Vs = 0.5f;

        public readonly VoxelGrid Grid = new VoxelGrid(Size, Size, Size, Vs);
        private readonly byte[] _was;
        private readonly NativeArray<Color32> _colors = new NativeArray<Color32>(new[] { new Color32(255, 255, 255, 255) }, Allocator.Persistent);
        private readonly NativeArray<byte> _intact = new NativeArray<byte>(Size * Size, Allocator.Persistent);
        private readonly NativeArray<float> _surface = new NativeArray<float>(Size * Size, Allocator.Persistent);
        private readonly TerrainEaseHistory _history = new TerrainEaseHistory(Chunk, All);
        private readonly Mesh[] _touched = new Mesh[All], _drawn = new Mesh[All];
        /// <summary>Per chunk: how many of its indices draw the ground as it is (0: not drawn yet); the rest is ground that is no more.</summary>
        private readonly int[] _whole = new int[All];
        private bool _begun;
        /// <summary>False: each drawing knows nothing of what is on the screen, and all of it is there at once.</summary>
        public bool Carries = true;
        /// <summary>Chunks are drawn before those round them, on purpose.</summary>
        public bool PartByPart;
        private readonly NativeArray<TerrainVertex>[] _verts = new NativeArray<TerrainVertex>[All];
        private readonly NativeArray<TerrainEaseVertex>[] _eases = new NativeArray<TerrainEaseVertex>[All];
        private readonly NativeArray<int>[] _tris = new NativeArray<int>[All];
        private readonly int2[][] _faces = new int2[All][];
        private float _now;
        /// <summary>When each sample was ground last, as far as anybody took note (<see cref="Remember"/>).</summary>
        private float[] _ground;

        public static readonly GroundRelief[] Reliefs =
        {
            GroundRelief.Soil, GroundRelief.Clay, GroundRelief.Rock, GroundRelief.Rock, GroundRelief.Rock, GroundRelief.Rock, GroundRelief.Rock, GroundRelief.Rock, GroundRelief.Spoil,
        };

        private readonly ReliefTable _reliefs;

        /// <param name="reliefs">The materials' reliefs, and last that of loose ground; none: <see cref="Reliefs"/>.</param>
        public DrawnWorld(GroundRelief[] reliefs = null)
        {
            _reliefs = new ReliefTable(reliefs ?? Reliefs);
            for (var z = 0; z < Size; z++)
            for (var x = 0; x < Size; x++)
            {
                var h = 28f + Mathf.Sin(x * 0.21f) * 1.2f + Mathf.Cos(z * 0.17f);
                var s = _surface;
                s[z * Size + x] = h;
                for (var y = 0; y < Size; y++)
                {
                    var i = Grid.Index(x, y, z);
                    Grid.Density[i] = (byte)Mathf.Clamp(Mathf.RoundToInt((h - y) * 90f + 128f), 0, 255);
                    Grid.Material[i] = (byte)(y > 24 ? 0 : y > 18 ? 1 : 2);
                }
            }

            _was = new byte[Grid.Length];
            for (var i = 0; i < Grid.Length; i++) _was[i] = Grid.Density[i];
            for (var i = 0; i < All; i++)
            {
                _touched[i] = new Mesh();
                _drawn[i] = new Mesh();
            }
        }

        /// <summary>How finely a chunk is drawn: at one level, or (0) at levels that meet at every border.</summary>
        public static Func<int3, int> Level(int level) => c => level == 0 ? 1 << ((c.x + c.y * 2 + c.z) % 3) : level;

        private static int3 Origin(int chunk) => new int3(chunk % Chunks, chunk / (Chunks * Chunks), chunk / Chunks % Chunks) * Chunk;

        /// <summary>Every chunk as it is touched, and as it is drawn at these levels.</summary>
        public void Draw(Func<int3, int> level, float relief, float now, List<Face> coarse, List<Face> fine)
        {
            var all = new List<int>();
            for (var i = 0; i < All; i++) all.Add(i);
            Draw(all, level, relief, now);
            if (coarse != null)
                foreach (var i in all) ReadTouched(i, coarse);
            if (fine != null)
                foreach (var i in all) ReadDrawn(i, fine);
        }

        /// <summary>As in play: of a change between two cells only the chunks it reaches are drawn anew.</summary>
        public void Redraw(Vector3Int min, Vector3Int max, Func<int3, int> level, float relief, float now)
        {
            var keys = new List<int>();
            var grow = Vector3Int.one * (SurfaceRelax.Iterations + 2);
            min -= grow;
            max += grow;
            for (var i = 0; i < All; i++)
            {
                var o = Origin(i);
                if (o.x <= max.x && o.y <= max.y && o.z <= max.z && o.x + Chunk > min.x && o.y + Chunk > min.y && o.z + Chunk > min.z) keys.Add(i);
            }

            Draw(keys, level, relief, now);
        }

        /// <summary>These chunks alone.</summary>
        public void Draw(List<int> keys, Func<int3, int> level, float relief, float now)
        {
            _now = now;
            var intact = _intact;
            for (var z = 0; z < Size; z++)
            for (var x = 0; x < Size; x++)
            {
                var untouched = true;
                for (var y = (int)_surface[z * Size + x] - 1; y < Size && untouched; y++) untouched = Grid.Density[Grid.Index(x, y, z)] == _was[Grid.Index(x, y, z)];
                intact[z * Size + x] = (byte)(untouched ? 1 : 0);
            }

            var n = keys.Count;
            var origins = new NativeArray<int3>(n, Allocator.TempJob);
            var levels = new NativeArray<byte>(All, Allocator.TempJob);
            var slots = new NativeArray<int>(n, Allocator.TempJob);
            var around = TerrainEaseHistory.NoneAround(n, Allocator.TempJob);
            for (var i = 0; i < All; i++) levels[i] = (byte)level(Origin(i) / Chunk);
            _history.Begin();
            for (var i = 0; i < n; i++)
            {
                origins[i] = Origin(keys[i]);
                slots[i] = _history.Slot(keys[i], now);
            }

            for (var i = 0; i < n; i++)
            for (var dy = -1; dy <= 1; dy++)
            for (var dz = -1; dz <= 1; dz++)
            for (var dx = -1; dx <= 1; dx++)
            {
                var o = origins[i] / Chunk + new int3(dx, dy, dz);
                if (math.any(o < 0) || math.any(o >= Chunks)) continue;
                around[i * TerrainEaseHistory.Around + TerrainEaseHistory.AroundIndex(dx, dy, dz)] = _history.Peek((o.y * Chunks + o.z) * Chunks + o.x);
            }

            var counts = new NativeArray<int>(n, Allocator.TempJob);
            var bounds = new NativeArray<float3x2>(n, Allocator.TempJob);
            var dug = new NativeArray<byte>(n, Allocator.TempJob);
            var whole = new NativeArray<int>(n, Allocator.TempJob);
            var copies = new NativeArray<int>(n, Allocator.TempJob);
            var turning = new NativeArray<int>(n, Allocator.TempJob);
            var drawn = TerrainEaseHistory.NoneAround(n, Allocator.TempJob);
            Mesh[] touched = new Mesh[n], fresh = new Mesh[n];
            for (var i = 0; i < n; i++)
            {
                touched[i] = _touched[keys[i]];
                fresh[i] = _drawn[keys[i]];
                for (var k = 0; k < All && _begun && Carries; k++)
                {
                    var off = (Origin(k) - origins[i]) / Chunk;
                    if (math.all(math.abs(off) <= 1)) drawn[i * TerrainEaseHistory.Around + TerrainEaseHistory.AroundIndex(off.x, off.y, off.z)] = k;
                }
            }

            var data = Mesh.AllocateWritableMeshData(n);
            new SurfaceNetsJob
            {
                HistoryAround = around, HistorySlots = slots, HistoryWhich = _history.Which, HistoryFrom = _history.From, HistoryTo = _history.To,
                HistoryFromLook = _history.FromLook, HistoryToLook = _history.ToLook, Now = now,
                Vertex = Grid.NativeVertex, Density = Grid.NativeDensity, Material = Grid.NativeMaterial, Loose = Grid.NativeLoose, Detail = 1f, MaterialColors = _colors,
                ChunkOrigins = origins, SizeX = Size, SizeY = Size, SizeZ = Size, ChunkSize = Chunk, VoxelSize = Vs, Output = data, IndexCounts = counts, Bounds = bounds,
            }.Schedule(n, 1).Complete();
            Mesh.ApplyAndDisposeWritableMeshData(data, touched);
            using (var input = Mesh.AcquireReadOnlyMeshData(touched))
            using (var was = Mesh.AcquireReadOnlyMeshData(_drawn))
            {
                data = Mesh.AllocateWritableMeshData(n);
                var clock = System.Diagnostics.Stopwatch.StartNew();
                new TerrainRefineJob
                {
                    Input = input, Output = data, ChunkOrigins = origins, Vertex = Grid.NativeVertex, Intact = _intact, Surface = _surface, Levels = levels,
                    Reliefs = _reliefs, SizeX = Size, SizeY = Size, SizeZ = Size, ChunkSize = Chunk, ChunksX = Chunks, ChunksY = Chunks, ChunksZ = Chunks,
                    VoxelSize = Vs, Relief = relief, Bounds = bounds, Dug = dug, Whole = whole, Density = Grid.NativeDensity, Material = Grid.NativeMaterial, Loose = Grid.NativeLoose,
                    Drawn = was, DrawnAround = drawn, Now = now, Copies = copies, Turning = turning,
                }.Schedule(n, 1).Complete();
                Took = clock.Elapsed.TotalMilliseconds;
            }

            (Faces, Copied, Turning) = (0, 0, 0);
            for (var i = 0; i < n; i++)
            {
                var k = keys[i];
                Free(k);
                _whole[k] = whole[i];
                _bounds[k] = bounds[i];
                Faces += counts[i] / 6;
                Copied += copies[i];
                if (copies[i] < 0) AsItCame++;
                Turning += turning[i];
                var all = data[i].GetSubMesh(0).indexCount;
                _verts[k] = new NativeArray<TerrainVertex>(data[i].GetVertexData<TerrainVertex>(), Allocator.Persistent);
                _eases[k] = new NativeArray<TerrainEaseVertex>(data[i].GetVertexData<TerrainEaseVertex>(1), Allocator.Persistent);
                _tris[k] = new NativeArray<int>(data[i].GetIndexData<int>().GetSubArray(0, all), Allocator.Persistent);
                var faces = TerrainRefineJob.FacesOf(data[i].GetIndexData<int>(), Chunk);
                _faces[k] = faces.IsCreated ? faces.ToArray() : new int2[1];
            }

            Mesh.ApplyAndDisposeWritableMeshData(data, fresh, UnityEngine.Rendering.MeshUpdateFlags.DontValidateIndices | UnityEngine.Rendering.MeshUpdateFlags.DontRecalculateBounds);
            _begun = true;
            for (var i = 0; i < n; i++) _history.Wrote(slots[i]);
            origins.Dispose(); levels.Dispose(); slots.Dispose(); around.Dispose(); counts.Dispose(); bounds.Dispose(); dug.Dispose(); whole.Dispose(); copies.Dispose(); turning.Dispose(); drawn.Dispose();
        }

        /// <summary>
        /// A chunk as it was drawn last: its vertices and where they come from, its triangles and how many of their indices draw the ground that is, and the box all of it is in; and the mesh
        /// that is touched.
        /// </summary>
        public (NativeArray<TerrainVertex> Verts, NativeArray<TerrainEaseVertex> Eases, NativeArray<int> Tris, int Whole, float3x2 Bounds, Mesh Touched) Of(int chunk) =>
            (_verts[chunk], _eases[chunk], _tris[chunk], _whole[chunk], _bounds[chunk], _touched[chunk]);

        private readonly float3x2[] _bounds = new float3x2[All];

        /// <summary>How long the last drawing took on all threads (ms); of how many faces it was, how many of them were as they had been and only copied, and how many are in fours for a while.</summary>
        public double Took;
        public int Faces, Copied, Turning;
        /// <summary>How many chunks so far were drawn just as the mesher made them, since those round them were not as they are: none, where all that change are drawn together.</summary>
        public int AsItCame;

        /// <summary>How many triangles the ground that is, is drawn with; and is touched with.</summary>
        public (int Drawn, int Touched) Triangles
        {
            get
            {
                int drawn = 0, touched = 0;
                for (var k = 0; k < All; k++)
                {
                    drawn += _whole[k] / 3;
                    touched += (int)_touched[k].GetIndexCount(0) / 3;
                }

                return (drawn, touched);
            }
        }

        /// <summary>
        /// The edges of the ground that is, along the borders between the chunks (each has a face on either side, one a chunk): how many have one on one side only, as its ends are not the very same two
        /// points — where they go, where they set out from, and when —, how many there are, and how many of them are on their way. (The world's rim is open: it is left out.)
        /// </summary>
        public (int Open, int All, int Moving, string Where) Seams()
        {
            var sides = new Dictionary<((uint4, uint3), (uint4, uint3)), int>();
            for (var k = 0; k < All; k++)
            {
                if (_whole[k] == 0) continue;
                float3 origin = (float3)Origin(k) * Vs;
                var ends = new (uint4, uint3)[_verts[k].Length];
                var near = new bool[ends.Length];
                for (var v = 0; v < ends.Length; v++)
                {
                    float3 to = _verts[k][v].Position + origin, cell = to / Vs;
                    near[v] = math.any(math.abs(cell - math.round(cell / Chunk) * Chunk) <= 1.5f) && math.all(to.xz > 1f) && math.all(to.xz < (Size - 2) * Vs);
                    var from = _eases[k][v].From;
                    ends[v] = from.w > TerrainEase.LongAgo ? (math.asuint(new float4(to, from.w)), math.asuint(from.xyz + origin)) : (math.asuint(new float4(to, 0f)), math.asuint(to));
                }

                var tris = _tris[k];
                for (var t = 0; t < _whole[k]; t += 3)
                for (var i = 0; i < 3; i++)
                {
                    int a = tris[t + i], b = tris[t + (i + 1) % 3];
                    if (!near[a] || !near[b] || ends[a].Equals(ends[b])) continue; // (a side drawn coarser: its spare points fall together)
                    var edge = sides.ContainsKey((ends[b], ends[a])) ? (ends[b], ends[a]) : (ends[a], ends[b]);
                    sides[edge] = sides.TryGetValue(edge, out var n) ? n + 1 : 1;
                }
            }

            int open = 0, moving = 0;
            var where = "";
            foreach (var e in sides)
            {
                float4 to = math.asfloat(e.Key.Item1.Item1), on = math.asfloat(e.Key.Item2.Item1);
                float3 from = math.asfloat(e.Key.Item1.Item2);
                if (to.w != 0f && math.any(from != to.xyz)) moving++;
                if (e.Value % 2 == 0) continue;
                if (open++ < 3) where += $"{to.xyz} from {from} since {to.w} … {on.xyz} since {on.w}; ";
            }

            return (open, sides.Count, moving, where);
        }

        /// <summary>How many faces that are no more are still drawn.</summary>
        public int Leaving
        {
            get
            {
                var n = 0;
                for (var k = 0; k < All; k++)
                    if (_tris[k].IsCreated) n += (_tris[k].Length - _whole[k]) / 3;
                return n;
            }
        }

        /// <summary>
        /// The ground that is, held against what another one draws of the same ground: face by face, each corner of each triangle to the last bit, but for how long its normal is (that says since when
        /// it is there). How many faces that were; and of how many the other one has the two triangles alone (<paramref name="turning"/>): this one draws them in fours, on their way from being cut the other way.
        /// What they come to looks as those two do: each point of theirs is one of the other's, or half way along where its two triangles meet.
        /// </summary>
        public int SameAs(DrawnWorld other, string when, ref int turning)
        {
            var faces = 0;
            for (var k = 0; k < All; k++)
            {
                int2[] a = _faces[k], b = other._faces[k];
                if (a.Length != b.Length) throw new Exception($"{when}: chunk {k} is drawn with {a.Length - 1} faces, by the other with {b.Length - 1}");
                for (var f = 0; f + 1 < a.Length; f++)
                {
                    if (a[f].x != b[f].x) throw new Exception($"{when}: face {f} of chunk {k} is {a[f].x}, the other's {b[f].x}");
                    int n = a[f + 1].y - a[f].y, m = b[f + 1].y - b[f].y;
                    faces++;
                    if (m == 6 && n == 24)
                    {
                        turning++;
                        for (var i = 0; i < n; i++)
                            if (!IsOn(_verts[k][_tris[k][a[f].y + i]], other, k, b[f].y))
                                throw new Exception($"{when}: face {f} of chunk {k}, in fours, comes to {_verts[k][_tris[k][a[f].y + i]].Position}, and that is no point of the two triangles it is");
                        continue;
                    }

                    if (n != m) throw new Exception($"{when}: face {f} of chunk {k} is drawn with {n / 3} triangles, by the other with {m / 3}");
                    for (var i = 0; i < n; i++)
                    {
                        TerrainVertex p = _verts[k][_tris[k][a[f].y + i]], q = other._verts[k][other._tris[k][b[f].y + i]];
                        if (math.all(p.Position == q.Position) && math.all(p.WeightsA == q.WeightsA) && math.all(p.WeightsB == q.WeightsB) && p.Color.Equals(q.Color) &&
                            math.distancesq(math.normalize(p.Normal), math.normalize(q.Normal)) < 1e-10f) continue;
                        throw new Exception($"{when}: corner {i} of face {f} ({n / 6} squares) of chunk {k} is at {p.Position}, lit by {p.Normal}, {p.Color}, {p.WeightsA} {p.WeightsB} — the other's at {q.Position}, {q.Normal}, {q.Color}, {q.WeightsA} {q.WeightsB}");
                    }
                }
            }

            return faces;
        }

        private static bool IsOn(TerrainVertex p, DrawnWorld other, int k, int face)
        {
            TerrainVertex Corner(int i) => other._verts[k][other._tris[k][face + i]];
            for (var i = 0; i < 6; i++)
                if (math.all(p.Position == Corner(i).Position)) return true;
            for (var i = 0; i < 3; i++) // (a side of the one triangle that is one of the other's too)
            {
                TerrainVertex q = Corner(i), r = Corner((i + 1) % 3);
                int shared = 0;
                for (var j = 3; j < 6; j++) shared += math.all(Corner(j).Position == q.Position) || math.all(Corner(j).Position == r.Position) ? 1 : 0;
                if (shared == 2 && math.distance(p.Position, (q.Position + r.Position) * 0.5f) < 1e-5f && math.distance(math.normalize(p.Normal), math.normalize(q.Normal + r.Normal)) < 1e-4f &&
                    math.all(math.abs(p.WeightsA * 2f - q.WeightsA - r.WeightsA) < 1e-4f) && math.all(math.abs(p.WeightsB * 2f - q.WeightsB - r.WeightsB) < 1e-4f) && math.abs(p.Color.a * 2 - q.Color.a - r.Color.a) <= 2) return true;
            }

            return false;
        }

        /// <summary>
        /// Of the ground that is no more: how far any of it still has to go (m; no number at all: for ever), and how far what only shrinks into a point where it is.
        /// </summary>
        public (float Fall, float Shrink) Astray()
        {
            float fall = 0f, shrink = 0f;
            for (var k = 0; k < All; k++)
            {
                if (!_verts[k].IsCreated) continue;
                for (var i = _whole[k]; i + 2 < _tris[k].Length; i += 3)
                {
                    float3 a = _verts[k][_tris[k][i]].Position, b = _verts[k][_tris[k][i + 1]].Position, c = _verts[k][_tris[k][i + 2]].Position;
                    var point = math.all(a == b) && math.all(b == c);
                    for (var j = 0; j < 3; j++)
                    {
                        var v = _tris[k][i + j];
                        var from = _eases[k][v].From;
                        var far = from.w > 50f ? math.distance(from.xyz, _verts[k][v].Position) : 0f;
                        if (!math.isfinite(far) || !math.all(math.isfinite(_verts[k][v].Position))) far = float.PositiveInfinity;
                        fall = math.max(fall, far);
                        if (point) shrink = math.max(shrink, far);
                    }
                }
            }

            return (fall, shrink);
        }

        /// <summary>Takes note of what is ground at this moment: before every stroke, for <see cref="ThroughTheAir"/>.</summary>
        public void Remember(float now)
        {
            _ground ??= new float[Grid.Length];
            for (var i = 0; i < _ground.Length; i++)
                if (Grid.Density[i] >= VoxelGrid.Iso) _ground[i] = now;
        }

        /// <summary>
        /// Of the ground that is no more: how far (m) any of it still goes through what has been air all the while — a cave under it —, more than a metre from all that was ground.
        /// </summary>
        public float ThroughTheAir()
        {
            const float pace = 0.2f;
            var near = new bool[Grid.Length];
            for (var i = 0; i < near.Length; i++) near[i] = _ground[i] > _now - TerrainRefineJob.GoneSeconds - 0.3f;
            foreach (var step in new[] { 1, Size, Size * Size }) // (two samples more each way)
            for (var k = 0; k < 2; k++)
            {
                var was = (bool[])near.Clone();
                for (var i = step; i < near.Length - step; i++) near[i] = was[i] || was[i - step] || was[i + step];
            }

            var most = 0f;
            for (var k = 0; k < All; k++)
            {
                if (!_verts[k].IsCreated) continue;
                var origin = (float3)Origin(k) * Vs;
                for (var i = _whole[k]; i < _tris[k].Length; i++)
                {
                    var v = _tris[k][i];
                    float3 to = _verts[k][v].Position, at = TerrainEase.Drawn(_eases[k][v].From, to, _now), way = to - at;
                    float far = math.length(way), air = 0f;
                    if (far <= most) continue;
                    for (var d = 0f; d < far; d += pace)
                    {
                        var c = (int3)math.round((origin + at + way * (d / far)) / Vs);
                        if (math.all(c >= 0 & c < Size) && !near[Grid.Index(c.x, c.y, c.z)]) air += pace;
                    }

                    most = math.max(most, air);
                }
            }

            return most;
        }

        private void Free(int k)
        {
            if (!_verts[k].IsCreated) return;
            _verts[k].Dispose();
            _eases[k].Dispose();
            _tris[k].Dispose();
        }

        private void ReadTouched(int k, List<Face> into)
        {
            var o = (Vector3)(float3)Origin(k) * Vs;
            var m = _touched[k];
            var v = m.vertices;
            var n = m.normals;
            var t = m.triangles;
            for (var i = 0; i < t.Length; i += 3)
                into.Add(new Face { A = v[t[i]] + o, B = v[t[i + 1]] + o, C = v[t[i + 2]] + o, Na = n[t[i]], Nb = n[t[i + 1]], Nc = n[t[i + 2]] });
        }

        private void ReadDrawn(int k, List<Face> into)
        {
            var o = (Vector3)(float3)Origin(k) * Vs;
            var v = _verts[k];
            var e = _eases[k];
            var t = _tris[k];
            for (var i = 0; i < _whole[k]; i += 3)
            {
                TerrainVertex a = v[t[i]], b = v[t[i + 1]], c = v[t[i + 2]];
                into.Add(new Face
                {
                    A = (Vector3)a.Position + o, B = (Vector3)b.Position + o, C = (Vector3)c.Position + o, Na = a.Normal, Nb = b.Normal, Nc = c.Normal,
                    FromA = (Vector3)e[t[i]].From.xyz + o, FromB = (Vector3)e[t[i + 1]].From.xyz + o, FromC = (Vector3)e[t[i + 2]].From.xyz + o,
                });
            }
        }

        // ---------------------------------------------------------------- looking at it

        /// <summary>Lines of sight to a side of a picture, and how far apart they are (m).</summary>
        public const int Lines = 240;
        public const float Apart = 0.025f;

        /// <summary>
        /// The ground as the shader draws it at <paramref name="now"/>, along level lines of sight: per line how far it is (x; 0 nothing) and the way it is lit
        /// (yzw), and how squarely it is met. To be freed. <paramref name="whole"/>: without the ground that is no more.
        /// </summary>
        public NativeArray<float4> See(float now, Vector3 middle, Vector3 along, bool whole = false)
        {
            var picture = new NativeArray<float4>(Lines * Lines, Allocator.TempJob);
            using var stands = new NativeArray<float>(Lines * Lines, Allocator.TempJob);
            for (var k = 0; k < All; k++)
            {
                if (!_verts[k].IsCreated || _verts[k].Length == 0) continue;
                new Raster
                {
                    Verts = _verts[k], Eases = _eases[k], Tris = whole ? _tris[k].GetSubArray(0, _whole[k]) : _tris[k], Origin = (float3)Origin(k) * Vs - (float3)middle, Now = now,
                    Turn = math.transpose(new float3x3(Quaternion.LookRotation(along, Mathf.Abs(along.y) > 0.9f ? Vector3.forward : Vector3.up))), Out = picture, Stands = stands,
                }.Run();
            }

            return picture;
        }

        [BurstCompile(CompileSynchronously = true)]
        private struct Raster : IJob
        {
            [ReadOnly] public NativeArray<TerrainVertex> Verts;
            [ReadOnly] public NativeArray<TerrainEaseVertex> Eases;
            [ReadOnly] public NativeArray<int> Tris;
            public float3 Origin;
            public float3x3 Turn;
            public float Now;
            public NativeArray<float4> Out;
            public NativeArray<float> Stands;

            public void Execute()
            {
                const float far = 40f;
                var p = new NativeArray<float3>(Verts.Length, Allocator.Temp);
                var n = new NativeArray<float3>(Verts.Length, Allocator.Temp);
                var back = new NativeArray<float>(Verts.Length, Allocator.Temp);
                for (var i = 0; i < Verts.Length; i++)
                {
                    var v = Verts[i];
                    var e = Eases[i];
                    float3 at = v.Position, normal = math.normalize(v.Normal);
                    back[i] = TerrainEase.StandsBack(TerrainEase.Phase(v.Normal, Now));
                    if (e.From.w > 50f)
                    {
                        at = TerrainEase.Drawn(e.From, at, Now);
                        normal = math.normalize(math.lerp(normal, TerrainEase.UnpackNormal(e.Look.Look.zw), TerrainEase.LookLeft(Now - e.From.w)));
                    }

                    p[i] = math.mul(Turn, at + Origin) / new float3(Apart, Apart, 1f) + new float3(Lines * 0.5f, Lines * 0.5f, far);
                    n[i] = normal;
                }

                for (var i = 0; i + 2 < Tris.Length; i += 3)
                {
                    float3 a = p[Tris[i]], b = p[Tris[i + 1]], c = p[Tris[i + 2]];
                    var area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                    if (math.abs(area) < 1e-7f) continue;
                    var lo = math.max((int2)math.floor(math.min(a.xy, math.min(b.xy, c.xy))), 0);
                    var hi = math.min((int2)math.ceil(math.max(a.xy, math.max(b.xy, c.xy))), Lines - 1);
                    for (var y = lo.y; y <= hi.y; y++)
                    for (var x = lo.x; x <= hi.x; x++)
                    {
                        // (The lines of sight between the pixels' corners: a face's edge never runs along a row of them.)
                        var q = new float2(x + 0.4987f, y + 0.5021f);
                        var wa = ((b.x - q.x) * (c.y - q.y) - (b.y - q.y) * (c.x - q.x)) / area;
                        var wb = ((c.x - q.x) * (a.y - q.y) - (c.y - q.y) * (a.x - q.x)) / area;
                        var wc = 1f - wa - wb;
                        if (wa < -3e-4f || wb < -3e-4f || wc < -3e-4f) continue; // (on the very edge between two: both have it)
                        var z = a.z * wa + b.z * wb + c.z * wc;
                        var k = y * Lines + x;
                        var stands = z + back[Tris[i]] * wa + back[Tris[i + 1]] * wb + back[Tris[i + 2]] * wc;
                        if (Out[k].x > 0f && Stands[k] <= stands) continue;
                        Stands[k] = stands;
                        Out[k] = new float4(z, math.normalizesafe(n[Tris[i]] * wa + n[Tris[i + 1]] * wb + n[Tris[i + 2]] * wc));
                    }
                }
            }
        }

        /// <summary>How two pictures differ: how far the ground leapt (m, square to itself), and by how much its light turned (°).</summary>
        public struct Leap
        {
            public float Most, MostTurn;
            /// <summary>Lines of sight on which it leapt further than <see cref="Seen"/> (m), or its light turned by more than <see cref="SeenTurn"/> (°), and all.</summary>
            public int Leapt, Turned, All;
            /// <summary>Where it leapt the furthest (grid space, m).</summary>
            public Vector3 Where;
            public const float Seen = 0.004f, SeenTurn = 3f, Strayed = 0.02f;
            public float Share => Leapt / (float)Mathf.Max(1, All);
            public float ShareTurned => Turned / (float)Mathf.Max(1, All);

            public static Leap operator +(Leap a, Leap b) => new Leap
            {
                Most = Mathf.Max(a.Most, b.Most), MostTurn = Mathf.Max(a.MostTurn, b.MostTurn), Leapt = a.Leapt + b.Leapt, Turned = a.Turned + b.Turned, All = a.All + b.All,
                Where = b.Most > a.Most ? b.Where : a.Where,
            };

            /// <summary>The one with more to see of it; of both, the most it was off anywhere.</summary>
            public static Leap Worse(Leap a, Leap b)
            {
                var worse = Mathf.Max(a.Share, a.ShareTurned) >= Mathf.Max(b.Share, b.ShareTurned) ? a : b;
                (worse.Most, worse.MostTurn, worse.Where) = (Mathf.Max(a.Most, b.Most), Mathf.Max(a.MostTurn, b.MostTurn), b.Most > a.Most ? b.Where : a.Where);
                return worse;
            }

            public override string ToString() =>
                $"{Share * 100f:0.00} % leapt, {Most * 1000f:0.0} mm at most (at {Where.x / Vs:0.0}, {Where.y / Vs:0.0}, {Where.z / Vs:0.0}), light turned on {ShareTurned * 100f:0.00} %, by {MostTurn:0.0}° at most";
        }

        /// <summary>The leap from one picture to the other. At an outline a hair's breadth is a metre along the line of sight: each line is held against its neighbours' too.</summary>
        public static Leap Between(NativeArray<float4> was, NativeArray<float4> now, Vector3 middle, Vector3 along) =>
            Compare(was, now, default, middle, along);

        /// <summary>
        /// What is seen on the way from one picture to another (<paramref name="during"/>) that lies neither at the one, nor at the other, nor between them: a hole in the
        /// ground, a sheet of it flying about.
        /// </summary>
        public static Leap Stray(NativeArray<float4> was, NativeArray<float4> now, NativeArray<float4> during, Vector3 middle, Vector3 along) =>
            Compare(was, now, during, middle, along);

        private static Leap Compare(NativeArray<float4> was, NativeArray<float4> now, NativeArray<float4> during, Vector3 middle, Vector3 along)
        {
            using var sum = new NativeArray<Leap>(1, Allocator.TempJob);
            using var none = new NativeArray<float4>(1, Allocator.TempJob);
            new Comparing
            {
                Was = was, Now = now, During = during.IsCreated ? during : none, Sum = sum, Middle = middle, Along = along,
                Turn = new float3x3(Quaternion.LookRotation(along, Mathf.Abs(along.y) > 0.9f ? Vector3.forward : Vector3.up)),
            }.Run();
            return sum[0];
        }

        [BurstCompile(CompileSynchronously = true)]
        private struct Comparing : IJob
        {
            [ReadOnly] public NativeArray<float4> Was, Now, During;
            public NativeArray<Leap> Sum;
            public float3 Middle, Along;
            public float3x3 Turn;

            public void Execute()
            {
                var leap = new Leap();
                for (var y = 1; y < Lines - 1; y++)
                for (var x = 1; x < Lines - 1; x++)
                {
                    var k = y * Lines + x;
                    float4 a = Was[k], b = Now[k];
                    if (a.x == 0f || b.x == 0f) continue;
                    leap.All++;
                    float loA = float.MaxValue, hiA = 0f, loB = float.MaxValue, hiB = 0f;
                    for (var dy = -1; dy <= 1; dy++)
                    for (var dx = -1; dx <= 1; dx++)
                    {
                        float za = Was[k + dy * Lines + dx].x, zb = Now[k + dy * Lines + dx].x;
                        loA = math.min(loA, za); hiA = math.max(hiA, za);
                        loB = math.min(loB, zb); hiB = math.max(hiB, zb);
                    }

                    float off, square;
                    if (During.Length > 1)
                    {
                        var c = During[k];
                        off = c.x == 0f ? 10f : math.max(0f, math.max(math.min(loA, loB) - c.x, c.x - math.max(hiA, hiB)));
                        square = math.max(0.1f, math.abs(math.dot(c.yzw, Along)));
                    }
                    else
                    {
                        off = math.max(0f, math.max(math.max(loB - a.x, a.x - hiB), math.max(loA - b.x, b.x - hiA)));
                        square = math.max(0.1f, math.min(math.abs(math.dot(a.yzw, Along)), math.abs(math.dot(b.yzw, Along))));
                    }

                    off *= square;
                    var seen = During.Length > 1 ? Leap.Strayed : Leap.Seen;
                    if (off > seen) leap.Leapt++;

                    if (off > leap.Most)
                    {
                        leap.Most = off;
                        leap.Where = Middle + math.mul(Turn, new float3((x + 0.5f - Lines * 0.5f) * Apart, (y + 0.5f - Lines * 0.5f) * Apart, a.x - 40f));
                    }

                    if (off > seen || During.Length > 1) continue;
                    var light = Angle(a, b);
                    // (Beside an edge the line meets another face: the light there is held against the neighbours' as well.)
                    if (light > Leap.SeenTurn)
                        for (var dy = -1; dy <= 1; dy++)
                        for (var dx = -1; dx <= 1; dx++)
                            light = math.min(light, Angle(a, Now[k + dy * Lines + dx]));
                    if (light > Leap.SeenTurn) leap.Turned++;
                    leap.MostTurn = math.max(leap.MostTurn, light);
                }

                Sum[0] = leap;
            }

            private static float Angle(float4 a, float4 b) => math.degrees(math.acos(math.clamp(math.dot(a.yzw, b.yzw), -1f, 1f)));
        }

        public void Dispose()
        {
            if (!PartByPart && AsItCame > 0) NUnit.Framework.Assert.Fail($"{AsItCame} chunks were drawn as if those round them were not there");
            Grid.Dispose();
            _colors.Dispose();
            _intact.Dispose();
            _surface.Dispose();
            _history.Dispose();
            _reliefs.Dispose();
            for (var i = 0; i < All; i++)
            {
                UnityEngine.Object.DestroyImmediate(_touched[i]);
                UnityEngine.Object.DestroyImmediate(_drawn[i]);
                Free(i);
            }
        }
    }
}
