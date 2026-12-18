using System.Collections.Generic;
using NUnit.Framework;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>
    /// The drawn terrain moves to a new shape over a moment: a rebuilt chunk's vertices remember where their cell's vertex
    /// was drawn and are drawn on the way from there.
    /// </summary>
    public class TerrainEaseTests
    {
        private const int Size = 34, Chunk = 16;
        private VoxelGrid _g;
        private TerrainEaseHistory _history;
        private NativeArray<Color32> _colors;

        [SetUp]
        public void SetUp()
        {
            _g = new VoxelGrid(Size, Size, Size, 0.5f);
            for (var y = 0; y < Size; y++)
            for (var z = 0; z < Size; z++)
            for (var x = 0; x < Size; x++)
            {
                var h = 8.3f + Mathf.Sin(x * 0.4f) * 0.6f; // gently rolling ground inside the first chunk
                _g.Density[_g.Index(x, y, z)] = (byte)Mathf.Clamp(Mathf.RoundToInt((h - y) * 255f + 128f), 0, 255);
            }

            _history = new TerrainEaseHistory(Chunk, 4);
            _colors = new NativeArray<Color32>(new[] { new Color32(255, 255, 255, 255) }, Allocator.Persistent);
        }

        [TearDown]
        public void TearDown()
        {
            _history.Dispose();
            _colors.Dispose();
            _g.Dispose();
        }

        /// <summary>Meshes chunk (0, 0, 0) at ease-clock time <paramref name="now"/>; returns each vertex's position and easing.</summary>
        private int[] _triangles;
        private Color32[] _colours;
        private Vector4[] _fromLook;

        private (Vector3[] positions, Vector4[] ease) Build(float now, bool remember = true)
        {
            var built = BuildBatch(now, remember, int3.zero)[0];
            Assert.Greater(built.positions.Length, 50, "the chunk has surface");
            return built;
        }

        private static int KeyOf(int3 chunk) => (chunk.y * 4 + chunk.z) * 4 + chunk.x;

        /// <summary>The triangles of each chunk of the last batch.</summary>
        private int[][] _trianglesOf;

        /// <summary>
        /// Meshes the chunks at these origins in one batch, as the world does: each is told the history slots of the chunks
        /// around it. Returns each one's vertices (in its own space) and their easing; the first one's triangles, colours
        /// and looks are kept in the fields.
        /// </summary>
        private (Vector3[] positions, Vector4[] ease)[] BuildBatch(float now, bool remember, params int3[] at)
        {
            var n = at.Length;
            var origins = new NativeArray<int3>(at, Allocator.TempJob);
            var counts = new NativeArray<int>(n, Allocator.TempJob);
            var bounds = new NativeArray<float3x2>(n, Allocator.TempJob);
            var around = TerrainEaseHistory.NoneAround(n, Allocator.TempJob);
            var slots = new NativeArray<int>(n, Allocator.TempJob);
            _history.Begin();
            for (var i = 0; i < n; i++) slots[i] = remember ? _history.Slot(KeyOf(at[i] / Chunk), now) : -1;
            for (var i = 0; i < n; i++)
            {
                var chunk = at[i] / Chunk;
                for (var dy = -1; dy <= 1; dy++)
                for (var dz = -1; dz <= 1; dz++)
                for (var dx = -1; dx <= 1; dx++)
                {
                    var other = chunk + new int3(dx, dy, dz);
                    var slot = math.any(other < 0) || math.any(other > 3) ? -1 : _history.Peek(KeyOf(other));
                    around[i * TerrainEaseHistory.Around + TerrainEaseHistory.AroundIndex(dx, dy, dz)] = slot;
                }
            }

            var data = Mesh.AllocateWritableMeshData(n);
            new SurfaceNetsJob
            {
                HistoryAround = around, HistorySlots = slots, HistoryWhich = _history.Which, HistoryFrom = _history.From, HistoryTo = _history.To,
                HistoryFromLook = _history.FromLook, HistoryToLook = _history.ToLook, Now = now,
                Vertex = _g.NativeVertex, Density = _g.NativeDensity, Material = _g.NativeMaterial, Loose = _g.NativeLoose, Detail = 1f, MaterialColors = _colors,
                ChunkOrigins = origins, SizeX = Size, SizeY = Size, SizeZ = Size, ChunkSize = Chunk, VoxelSize = _g.VoxelSize, Output = data,
                IndexCounts = counts, Bounds = bounds,
            }.Schedule(n, 1).Complete();
            for (var i = 0; i < n; i++) _history.Wrote(slots[i]);
            var meshes = new Mesh[n];
            for (var i = 0; i < n; i++) meshes[i] = new Mesh();
            Mesh.ApplyAndDisposeWritableMeshData(data, meshes);
            var built = new (Vector3[] positions, Vector4[] ease)[n];
            _trianglesOf = new int[n][];
            for (var i = 0; i < n; i++)
            {
                var positions = meshes[i].vertices;
                var ease = new List<Vector4>();
                meshes[i].GetUVs(2, ease);
                _trianglesOf[i] = meshes[i].triangles;
                if (i == 0)
                {
                    _triangles = meshes[i].triangles;
                    _colours = meshes[i].colors32;
                    var fromLook = new List<Vector4>();
                    meshes[i].GetUVs(3, fromLook);
                    _fromLook = fromLook.ToArray();
                }

                Object.DestroyImmediate(meshes[i]);
                Assert.AreEqual(positions.Length, ease.Count, "every vertex carries its easing");
                built[i] = (positions, ease.ToArray());
            }

            origins.Dispose();
            counts.Dispose();
            bounds.Dispose();
            around.Dispose();
            slots.Dispose();
            return built;
        }

        private void Pour(int x, int z, int units) =>
            Assert.AreEqual(0, VoxelEditor.Deposit(_g, new[] { true }, _g.Index(x, 8, z), 0, units, null));

        private static Vector3 Drawn(Vector4 ease, Vector3 to, float now) =>
            TerrainEase.Drawn(new float4(ease.x, ease.y, ease.z, ease.w), to, now);

        // ---------------------------------------------------------------- the ease itself

        [TestCase(0f, 1f)]
        [TestCase(0.12f, 0.368f)]
        [TestCase(0.36f, 0.05f)]
        [TestCase(2f, 0f)]
        public void AVertexClosesTheDistanceLeft_BySharesInTime(float elapsed, float left)
        {
            Assert.AreEqual(left, TerrainEase.Left(elapsed), 0.002f);
            var at = TerrainEase.Drawn(new float4(0, 1, 0, 10f), new float3(0, 2, 0), 10f + elapsed);
            Assert.AreEqual(2f - left, at.y, 0.002f);
        }

        [TestCase(0.03f)]
        [TestCase(0.1f)]
        [TestCase(0.3f)]
        public void RestartedMidWay_ItCarriesOnFromWhereItIsDrawn(float after)
        {
            var from = new float4(0, 1, 0, 5f);
            var to = new float3(0, 2, 0);
            var here = TerrainEase.Drawn(from, to, 5f + after);
            var further = new float3(0, 2.5f, 0); // the ground moved again: a new target
            var restarted = new float4(here, 5f + after);
            Assert.AreEqual(here.y, TerrainEase.Drawn(restarted, further, 5f + after).y, 1e-5f, "no jump at the restart");
            Assert.Greater(TerrainEase.Drawn(restarted, further, 5f + after + 0.02f).y, here.y, "and on it goes");
        }

        [Test]
        public void AMeshWithoutTheEasingStream_ReadsAsArrived()
        {
            // Missing vertex data reads as zeros (or w = 1): against the offset clock that is long ago.
            Assert.AreEqual(0f, TerrainEase.Left(TerrainEase.ClockOffset - 1f), 1e-6f);
            Assert.AreEqual(0f, TerrainEase.Left(TerrainEase.ClockOffset - TerrainEase.LongAgo), 1e-6f);
        }

        // ---------------------------------------------------------------- the mesher remembers where vertices were drawn

        [Test]
        public void AFirstBuild_DrawsEveryVertexWhereItIs()
        {
            var (positions, ease) = Build(10f);
            for (var i = 0; i < positions.Length; i++)
                Assert.Less(Vector3.Distance(positions[i], Drawn(ease[i], positions[i], 10f)), 1e-5f, $"vertex {i}");
        }

        [Test]
        public void ARebuildOfUnchangedGround_MovesNothing()
        {
            Build(10f);
            var (positions, ease) = Build(11f);
            for (var i = 0; i < positions.Length; i++)
            {
                Assert.AreEqual(TerrainEase.LongAgo, ease[i].w, $"vertex {i} is not on its way anywhere");
                Assert.Less(Vector3.Distance(positions[i], Drawn(ease[i], positions[i], 11f)), 1e-5f);
            }
        }

        [TestCase(40)]
        [TestCase(120)]
        [TestCase(400)]
        public void WhenTheGroundChanges_VerticesSetOutFromWhereTheyWereDrawn(int units)
        {
            var (before, _) = Build(10f);
            var was = new Dictionary<Vector2Int, Vector3>();
            foreach (var p in before) was[Key(p)] = p;
            Pour(8, 8, units);
            Pour(9, 8, units);
            var (after, ease) = Build(20f);

            int moved = 0, checkedOld = 0;
            var farthest = 0f;
            for (var i = 0; i < after.Length; i++)
            {
                var now = Drawn(ease[i], after[i], 20f);
                if (ease[i].w < 0f)
                {
                    Assert.Less(Vector3.Distance(after[i], now), 1e-5f, "a vertex that is not moving is drawn where it is");
                    continue;
                }

                moved++;
                Assert.AreEqual(20f, ease[i].w, 1e-4f, "it set out now");
                farthest = Mathf.Max(farthest, Vector3.Distance(after[i], now));
                // A vertex of a cell that had one before sets out from exactly where that one was.
                if (was.TryGetValue(Key(after[i]), out var old) && Vector3.Distance(old, now) < 1e-4f) checkedOld++;
                // Drawn at the instant of the rebuild, nothing has moved yet: the surface is where it was (a vertex of a
                // cell that had none starts at the height of the one under or over it — near, on this rolling ground).
                Assert.Less(Mathf.Abs(now.y - NearestHeight(before, now)), 0.12f, $"vertex {i} is drawn off the old surface at the rebuild");
            }

            Assert.Greater(moved, 3, "the pour moved vertices");
            Assert.Greater(checkedOld, 0, "vertices of cells that had one set out from it");
            Assert.Greater(farthest, 0.01f, "and they have somewhere to go");

            // Later, they have arrived.
            for (var i = 0; i < after.Length; i++)
                Assert.Less(Vector3.Distance(after[i], Drawn(ease[i], after[i], 22f)), 1e-3f, "arrived two seconds on");
        }

        /// <summary>Height of the surface made of <paramref name="points"/> over a column: the sheet nearest to <paramref name="near"/> (NaN: none there).</summary>
        private float HeightAt(Vector3[] points, float x, float z, float near)
        {
            var best = float.NaN;
            for (var t = 0; t + 2 < _triangles.Length; t += 3)
            {
                Vector3 a = points[_triangles[t]], b = points[_triangles[t + 1]], c = points[_triangles[t + 2]];
                var det = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
                if (Mathf.Abs(det) < 1e-9f) continue;
                var u = ((b.z - c.z) * (x - c.x) + (c.x - b.x) * (z - c.z)) / det;
                var v = ((c.z - a.z) * (x - c.x) + (a.x - c.x) * (z - c.z)) / det;
                var w = 1f - u - v;
                if (u < -1e-4f || v < -1e-4f || w < -1e-4f) continue;
                var y = u * a.y + v * b.y + w * c.y;
                if (float.IsNaN(best) || Mathf.Abs(y - near) < Mathf.Abs(best - near)) best = y;
            }

            return best;
        }

        /// <summary>
        /// The whole point: as ground is added little by little — through every change of the mesh's make-up on the way
        /// (new vertices, cells crossing the surface level, vertices re-placed by the smoothing) — the surface as drawn at
        /// the moment of each rebuild is the surface that was drawn just before it. Then it moves there.
        /// </summary>
        [TestCase(8, 8, 4, 0.02f)]
        [TestCase(8, 8, 16, 0.02f)]
        [TestCase(11, 5, 6, 0.02f)]
        // The leftover: where the mesh's make-up changes (a column standing two cells proud of its neighbours), triangles
        // come and go, and the surface between vertices that have not moved is not the one it was. Held to what it is now.
        [TestCase(5, 11, 8, 0.2f)]
        public void AtEveryRebuild_TheSurfaceIsDrawnWhereItWas(int px, int pz, int unitsAStep, float allowed)
        {
            var (positions, _) = Build(10f);
            var triangles = _triangles;
            var now = 10f;
            float worst = 0f, moved = 0f;
            var where = string.Empty;
            for (var step = 0; step < 120; step++)
            {
                // Sample the surface drawn before the change (everything has long arrived: it is the last build's shape).
                var before = new float[11 * 11];
                var oldTriangles = _triangles;
                for (var k = 0; k < before.Length; k++)
                    before[k] = HeightAt(positions, (px - 1.5f + (k % 11) * 0.3f) * 0.5f, (pz - 1.5f + (k / 11) * 0.3f) * 0.5f, 100f);

                Pour(px, pz, unitsAStep);
                now += 10f;
                var (after, ease) = Build(now);
                var drawn = new Vector3[after.Length];
                for (var i = 0; i < after.Length; i++) drawn[i] = Drawn(ease[i], after[i], now);
                for (var k = 0; k < before.Length; k++)
                {
                    if (float.IsNaN(before[k])) continue;
                    float x = (px - 1.5f + (k % 11) * 0.3f) * 0.5f, z = (pz - 1.5f + (k / 11) * 0.3f) * 0.5f;
                    var at = HeightAt(drawn, x, z, before[k]);
                    var target = HeightAt(after, x, z, before[k]);
                    if (float.IsNaN(at)) continue;
                    if (!float.IsNaN(target)) moved = Mathf.Max(moved, Mathf.Abs(target - before[k]));
                    if (Mathf.Abs(at - before[k]) <= worst) continue;
                    worst = Mathf.Abs(at - before[k]);
                    where = $"step {step} ({(step + 1) * unitsAStep} units in), at {x:F2}, {z:F2}: drawn {at:F3}, was {before[k]:F3}, going to {target:F3}";
                    // Vertices near it that turned up without coming from anywhere.
                    var orphans = 0;
                    for (var i = 0; i < after.Length; i++)
                    {
                        if (ease[i].w > 0f || Mathf.Abs(after[i].x - x) > 0.6f || Mathf.Abs(after[i].z - z) > 0.6f) continue;
                        var near = false;
                        foreach (var q in positions) near |= (q - after[i]).sqrMagnitude < 1e-4f;
                        if (near) continue;
                        orphans++;
                        where += $" [new, not eased: {after[i].x:F2},{after[i].y:F2},{after[i].z:F2}]";
                    }

                    where += $" ({orphans} vertices appeared without easing)";
                }

                positions = after;
            }

            Assert.Greater(moved, 0.03f, "the mesh did re-place the surface by centimetres at a stroke along the way");
            Assert.Less(worst, allowed, $"at a rebuild the surface was drawn {worst * 100f:F1} cm off where it had been ({where}); the target moved by up to {moved * 100f:F1} cm at once");
        }

        // ---------------------------------------------------------------- the seam between two chunks

        /// <summary>
        /// The outermost cells of a chunk are its neighbour's too, and each builds its own copy of their vertices. While
        /// they ease, both copies are drawn at one place — or the seam opens and one sees the void through the ground
        /// (which is what happened while digging: each chunk looked for where a new vertex came from among its own cells).
        /// </summary>
        [TestCase(1, 0, 0, 16, 8, 60, 14)] // side by side in x: ground poured on the line between them
        [TestCase(0, 0, 1, 8, 16, 60, 14)] // … in z
        [TestCase(1, 0, 0, 15, 11, 25, 30)] // a slow heap beside the line
        [TestCase(1, 0, 1, 16, 16, 60, 14)] // corner to corner
        [TestCase(0, 1, 0, 8, 8, 220, 14)] // one above the other: a heap growing up through the layer between them
        public void AVertexTwoChunksShare_IsDrawnAtOnePlaceByBoth(int dx, int dy, int dz, int px, int pz, int unitsAStep, int steps)
        {
            var other = new int3(dx, dy, dz) * Chunk;
            var now = 10f;
            BuildBatch(now, true, int3.zero, other);
            int shared = 0, easing = 0;
            var worst = 0f;
            var where = string.Empty;
            for (var step = 0; step < steps; step++)
            {
                Pour(px, pz, unitsAStep);
                now += 0.05f; // rebuilt again mid-way, as it is while clods go in or a tool digs
                var both = BuildBatch(now, true, int3.zero, other);
                Apart(both[0], both[1], other, now, ref shared, ref easing, ref worst, ref where, $"step {step}");
            }

            Assert.Greater(shared, 20, "the two chunks share vertices");
            Assert.Greater(easing, 5, "and some of them were on their way");
            Assert.AreEqual(0f, worst, $"a shared vertex was drawn {worst * 1000f:G3} mm apart by its two chunks ({where})");
        }

        /// <summary>How far apart two chunks draw the vertices they share, at a moment.</summary>
        private static void Apart((Vector3[] positions, Vector4[] ease) a, (Vector3[] positions, Vector4[] ease) b, int3 other, float at,
            ref int shared, ref int easing, ref float worst, ref string where, string when)
        {
            var offset = new Vector3(other.x, other.y, other.z) * 0.5f;
            var mine = new Dictionary<Vector3Int, int>();
            for (var i = 0; i < a.positions.Length; i++) mine[Vector3Int.RoundToInt(a.positions[i] * 2000f)] = i;
            for (var j = 0; j < b.positions.Length; j++)
            {
                // The same vertex in both: going to the same place.
                if (!mine.TryGetValue(Vector3Int.RoundToInt((b.positions[j] + offset) * 2000f), out var i)) continue;
                shared++;
                if (a.ease[i].w > 0f || b.ease[j].w > 0f) easing++;
                // Moved to the world, both ends of the way are the same in the two chunks — to the last bit: the shader
                // eases in the world's space (TerrainEasedPositionWS), so what it draws is the same too.
                Vector3 toA = a.positions[i], toB = b.positions[j] + offset;
                Vector3 fromA = new Vector3(a.ease[i].x, a.ease[i].y, a.ease[i].z), fromB = new Vector3(b.ease[j].x, b.ease[j].y, b.ease[j].z) + offset;
                var exact = toA == toB && toA.x == toB.x && toA.y == toB.y && toA.z == toB.z
                            && fromA.x == fromB.x && fromA.y == fromB.y && fromA.z == fromB.z && a.ease[i].w == b.ease[j].w;
                Vector3 one = Vector3.Lerp(toA, fromA, TerrainEase.Left(at - a.ease[i].w)), two = Vector3.Lerp(toB, fromB, TerrainEase.Left(at - b.ease[j].w));
                var apart = Vector3.Distance(one, two);
                if (!exact && apart == 0f) apart = 1e-7f; // not the same numbers, though the same place this time
                if (apart <= worst) continue;
                worst = apart;
                where = $"{when}, the vertex going to {a.positions[i]}: drawn at {one} by one chunk and at {two} by the other";
            }
        }

        /// <summary>
        /// Only one of the two is remembered (the history has room for one): still one place. The chunk that is not
        /// remembered goes by what is remembered of its neighbour's cells, or neither eases.
        /// </summary>
        [TestCase(1, 0, 0, 16, 8, 60, true)]
        [TestCase(1, 0, 0, 16, 8, 60, false)]
        [TestCase(0, 1, 0, 8, 8, 220, true)]
        [TestCase(0, 1, 0, 8, 8, 220, false)]
        public void AVertexTwoChunksShare_IsDrawnAtOnePlace_WhenOnlyOneOfThemIsRemembered(int dx, int dy, int dz, int px, int pz, int unitsAStep,
            bool theFirst)
        {
            _history.Dispose();
            _history = new TerrainEaseHistory(Chunk, 1);
            var other = new int3(dx, dy, dz) * Chunk;
            var now = 10f;
            int shared = 0, easing = 0;
            var worst = 0f;
            var where = string.Empty;
            for (var step = 0; step < 15; step++)
            {
                if (step > 0) Pour(px, pz, unitsAStep);
                now += 0.05f;
                // The slot goes to the chunk named first.
                var both = theFirst ? BuildBatch(now, true, int3.zero, other) : BuildBatch(now, true, other, int3.zero);
                var (a, b) = theFirst ? (both[0], both[1]) : (both[1], both[0]);
                Apart(a, b, other, now, ref shared, ref easing, ref worst, ref where, $"step {step}");
            }

            Assert.Greater(shared, 20, "the two chunks share vertices");
            Assert.AreEqual(0f, worst, $"a shared vertex was drawn {worst * 1000f:G3} mm apart by its two chunks ({where})");
        }

        /// <summary>
        /// A chunk rebuilt beside one that is not (nothing of that one changed) draws the vertices they share exactly as
        /// that one still does — while they are on their way, too.
        /// </summary>
        [TestCase(1, 0, 0, 16, 8, 80)]
        [TestCase(0, 0, 1, 8, 16, 80)]
        [TestCase(0, 1, 0, 8, 8, 400, 2400)]
        public void AChunkRebuiltBesideOneThatIsNot_DrawsTheirVerticesAsThatOneStillDoes(int dx, int dy, int dz, int px, int pz, int units, int first = 0)
        {
            var other = new int3(dx, dy, dz) * Chunk;
            BuildBatch(10f, true, int3.zero, other);
            if (first > 0)
            {
                Pour(px, pz, first); // a heap up to the layer between the two, long settled
                BuildBatch(12f, true, int3.zero, other);
            }

            Pour(px, pz, units);
            var both = BuildBatch(20f, true, int3.zero, other); // both set out
            var stays = both[1];
            int shared = 0, easing = 0;
            var worst = 0f;
            var where = string.Empty;
            foreach (var later in new[] { 20.03f, 20.1f, 20.4f })
            {
                var again = BuildBatch(later, true, int3.zero)[0]; // only the first is rebuilt; the other's mesh is as it was
                foreach (var at in new[] { later, later + 0.05f, later + 0.3f })
                    Apart(again, stays, other, at, ref shared, ref easing, ref worst, ref where, $"rebuilt at {later}, seen at {at}");
            }

            Assert.Greater(shared, 20, "the two chunks share vertices");
            Assert.Greater(easing, 5, "and some of them were on their way");
            Assert.AreEqual(0f, worst, $"a shared vertex was drawn {worst * 1000f:G3} mm apart by its two chunks ({where})");
        }

        /// <summary>
        /// A chunk rebuilt on its own beside one of which nothing is known (it has no slot: never rebuilt lately) draws the
        /// vertices they share where that one draws them. Nothing is remembered of those cells, but that does not make
        /// their vertices new: taken for new, they set out from a neighbouring cell at every rebuild — and under running
        /// water or settling soil, where the rebuilds do not stop, never arrived: a crack along the whole border.
        /// </summary>
        // (The change is 8 cells from the seam: nearer, it would move the shared vertices and both chunks would be rebuilt.)
        [TestCase(1, 0, 0, 24, 8, 0)]
        [TestCase(0, 0, 1, 8, 24, 0)]
        [TestCase(0, 1, 0, 8, 8, 2400)]
        public void AChunkRebuiltBesideOneNothingIsKnownOf_DrawsTheirVerticesWhereThatOneDoes(int dx, int dy, int dz, int px, int pz, int heap)
        {
            var other = new int3(dx, dy, dz) * Chunk;
            if (heap > 0) Pour(px, pz, heap); // ground up to the layer between the two
            var stays = BuildBatch(10f, false, int3.zero)[0]; // drawn once, not remembered, not rebuilt again
            int shared = 0, easing = 0;
            var worst = 0f;
            var where = string.Empty;
            var now = 10f;
            for (var step = 0; step < 12; step++)
            {
                // A change well inside the other chunk (or none at all): it alone is rebuilt.
                if (heap == 0 && step % 2 == 1) Pour(px, pz, 30);
                now += 0.05f;
                var again = BuildBatch(now, true, other)[0];
                foreach (var at in new[] { now, now + 0.02f, now + 0.2f })
                    Apart(stays, again, other, at, ref shared, ref easing, ref worst, ref where, $"step {step}, seen at {at}");
            }

            Assert.Greater(shared, 20, "the two chunks share vertices");
            Assert.AreEqual(0f, worst, $"a shared vertex was drawn {worst * 1000f:G3} mm apart by its two chunks ({where})");
        }

        /// <summary>
        /// … and the seam costs no smoothness: as a heap grows across the line (or up through the layer) between two
        /// chunks, the surface drawn at each rebuild is the one that was drawn before it — vertices that appear in the
        /// cells the chunks share come out of the old surface like any other. (To keep the seam shut they once stood
        /// at their new place at a stroke: 35 cm jumps on the layer at the lawn's height.)
        /// </summary>
        [TestCase(1, 0, 0, 16, 8, 16, 60, 0.02f)]
        [TestCase(0, 0, 1, 8, 16, 16, 60, 0.02f)]
        [TestCase(0, 1, 0, 8, 8, 16, 220, 0.02f)]
        public void AcrossTheSeam_TheSurfaceIsDrawnWhereItWas(int dx, int dy, int dz, int px, int pz, int unitsAStep, int steps, float allowed)
        {
            var other = new int3(dx, dy, dz) * Chunk;
            var offset = new Vector3(other.x, other.y, other.z) * 0.5f;
            var now = 10f;
            var both = BuildBatch(now, true, int3.zero, other);
            float worst = 0f, moved = 0f, top = 0f;
            var where = string.Empty;
            for (var step = 0; step < steps; step++)
            {
                // The surface drawn before the change (everything has long arrived: it is the last build's shape).
                var positions = Whole(both, offset, 0f, false);
                var before = new float[11 * 11];
                for (var k = 0; k < before.Length; k++)
                    before[k] = HeightAt(positions, (px - 1.5f + (k % 11) * 0.3f) * 0.5f, (pz - 1.5f + (k / 11) * 0.3f) * 0.5f, 100f);

                Pour(px, pz, unitsAStep);
                now += 10f;
                both = BuildBatch(now, true, int3.zero, other);
                var after = Whole(both, offset, now, false);
                var drawn = Whole(both, offset, now, true);
                foreach (var q in after) top = Mathf.Max(top, q.y);
                for (var k = 0; k < before.Length; k++)
                {
                    if (float.IsNaN(before[k])) continue;
                    float x = (px - 1.5f + (k % 11) * 0.3f) * 0.5f, z = (pz - 1.5f + (k / 11) * 0.3f) * 0.5f;
                    var at = HeightAt(drawn, x, z, before[k]);
                    var target = HeightAt(after, x, z, before[k]);
                    if (float.IsNaN(at)) continue;
                    if (!float.IsNaN(target)) moved = Mathf.Max(moved, Mathf.Abs(target - before[k]));
                    if (Mathf.Abs(at - before[k]) <= worst) continue;
                    worst = Mathf.Abs(at - before[k]);
                    where = $"step {step} ({(step + 1) * unitsAStep} units in), at {x:F2}, {z:F2}: drawn {at:F3}, was {before[k]:F3}, going to {target:F3}";
                }

                if (dy > 0 && top > (Chunk + 2) * 0.5f) break; // the heap stands a metre above the layer between the two
            }

            if (dy > 0) Assert.Greater(top, Chunk * 0.5f + 0.3f, "the heap grew up through the layer between the two chunks");
            Assert.Greater(moved, 0.03f, "the mesh did re-place the surface by centimetres at a stroke along the way");
            Assert.Less(worst, allowed, $"at a rebuild the surface was drawn {worst * 100f:F1} cm off where it had been ({where}); the target moved by up to {moved * 100f:F1} cm");
        }

        /// <summary>Two chunks' meshes as one (the second moved to its place): where the vertices are going, or where they are drawn.</summary>
        private Vector3[] Whole((Vector3[] positions, Vector4[] ease)[] both, Vector3 offset, float now, bool drawn)
        {
            var points = new List<Vector3>();
            var triangles = new List<int>();
            for (var c = 0; c < both.Length; c++)
            {
                var first = points.Count;
                var (positions, ease) = both[c];
                for (var i = 0; i < positions.Length; i++)
                    points.Add((drawn ? Drawn(ease[i], positions[i], now) : positions[i]) + (c == 0 ? Vector3.zero : offset));
                foreach (var t in _trianglesOf[c]) triangles.Add(first + t);
            }

            _triangles = triangles.ToArray();
            return points.ToArray();
        }

        [Test]
        public void RebuiltAgainMidWay_VerticesCarryOnFromWhereTheyAreDrawn()
        {
            Build(10f);
            Pour(8, 8, 200);
            var (first, firstEase) = Build(20f);
            var drawnThen = new Dictionary<Vector2Int, Vector3>();
            for (var i = 0; i < first.Length; i++) drawnThen[Key(first[i])] = Drawn(firstEase[i], first[i], 20.05f);
            Pour(8, 8, 200);
            var (second, secondEase) = Build(20.05f); // 50 ms later: mid-way
            var carried = 0;
            for (var i = 0; i < second.Length; i++)
            {
                if (secondEase[i].w < 0f) continue;
                var now = Drawn(secondEase[i], second[i], 20.05f);
                foreach (var kv in drawnThen)
                {
                    if (Vector3.Distance(kv.Value, now) > 1e-4f) continue;
                    carried++;
                    break;
                }
            }

            Assert.Greater(carried, 3, "moving vertices set out from where the last build had them drawn at that instant");
        }

        [Test]
        public void WithoutHistory_NothingIsEased()
        {
            Build(10f, remember: false);
            Pour(8, 8, 300);
            var (positions, ease) = Build(20f, remember: false);
            for (var i = 0; i < positions.Length; i++) Assert.AreEqual(TerrainEase.LongAgo, ease[i].w);
        }

        private static Vector2Int Key(Vector3 p) => new Vector2Int(Mathf.RoundToInt(p.x * 4f), Mathf.RoundToInt(p.z * 4f));

        private static float NearestHeight(Vector3[] surface, Vector3 at)
        {
            var best = float.MaxValue;
            var y = 0f;
            foreach (var p in surface)
            {
                var d = (p.x - at.x) * (p.x - at.x) + (p.z - at.z) * (p.z - at.z);
                if (d >= best) continue;
                best = d;
                y = p.y;
            }

            return y;
        }

        // ---------------------------------------------------------------- the look eases too, more slowly

        [TestCase(0.05f)]
        [TestCase(0.2f)]
        [TestCase(0.6f)]
        public void ALookChangesMoreSlowlyThanAShape(float elapsed)
        {
            Assert.Greater(TerrainEase.LookLeft(elapsed), TerrainEase.Left(elapsed) * 1.3f, "more of the look's change is still to come than of the shape's");
            Assert.Less(TerrainEase.LookLeft(elapsed), 1f);
            Assert.AreEqual(0f, TerrainEase.LookLeft(10f), 1e-6f, "and it does arrive");
        }

        [TestCase(0f, 1f, 0f)]
        [TestCase(0.5f, 0.8f, -0.3f)]
        [TestCase(-0.9f, 0.1f, 0.4f)]
        [TestCase(0.2f, -0.7f, 0.6f)]
        public void ANormal_SurvivesPacking(float x, float y, float z)
        {
            var n = math.normalize(new float3(x, y, z));
            Assert.Less(Vector3.Angle(n, TerrainEase.UnpackNormal(TerrainEase.PackNormal(n))), 0.05f);
        }

        [TestCase(40)]
        [TestCase(120)]
        [TestCase(400)]
        public void WhenTheGroundGoesLoose_ItsLookSetsOutFromTheLookItHad(int units)
        {
            var (before, _) = Build(10f);
            var looseBefore = new Dictionary<Vector3Int, float>();
            for (var i = 0; i < before.Length; i++) looseBefore[Vector3Int.RoundToInt(before[i] * 1000f)] = _colours[i].a / 255f;
            Pour(8, 8, units);
            Pour(9, 8, units);
            var (after, ease) = Build(20f);

            int changed = 0, matched = 0;
            for (var i = 0; i < after.Length; i++)
            {
                var target = _colours[i].a / 255f;
                var from = _fromLook[i].x;
                if (ease[i].w < 0f)
                {
                    Assert.AreEqual(target, from, 0.005f, "a vertex that is not on its way looks as it is");
                    continue;
                }

                if (Mathf.Abs(target - from) > 0.02f) changed++;
                // It sets out with the look of the vertex it comes from (found by where that one was).
                var origin = Vector3Int.RoundToInt(new Vector3(ease[i].x, ease[i].y, ease[i].z) * 1000f);
                if (!looseBefore.TryGetValue(origin, out var was)) continue;
                matched++;
                Assert.AreEqual(was, from, 0.005f, $"vertex {i} sets out as loose as the vertex it comes from was");
                // … and is on its way: half a second on it is most of the way there, at once it is where it was.
                var half = Mathf.Lerp(target, from, TerrainEase.LookLeft(0.5f));
                Assert.LessOrEqual(Mathf.Abs(half - target), Mathf.Abs(from - target) * 0.25f + 1e-4f);
            }

            Assert.Greater(changed, 3, "the pour made ground loose where it was not");
            Assert.Greater(matched, 3);
        }

        [Test]
        public void ALookRestartedMidWay_CarriesOnFromWhereItIs()
        {
            var from = new TerrainLook { Look = new float4(0f, 0f, 0.5f, 0.5f) };
            var to = new TerrainLook { Look = new float4(1f, 0f, 0.5f, 0.5f) };
            var here = TerrainEase.Drawn(from, to, 5f, 5.2f);
            Assert.That(here.Look.x, Is.InRange(0.3f, 0.6f), "part of the way after 0.2 s");
            var further = new TerrainLook { Look = new float4(0.2f, 0f, 0.5f, 0.5f) }; // the ground was re-weighed again
            Assert.AreEqual(here.Look.x, TerrainEase.Drawn(here, further, 5.2f, 5.2f).Look.x, 1e-5f, "no jump at the restart");
        }

        // ---------------------------------------------------------------- the history

        [Test]
        public void TheHistory_KeepsAChunksSlot_AndGivesUpOnlyOneWhoseChunkHasComeToRest()
        {
            using var h = new TerrainEaseHistory(Chunk, 2);
            h.Begin();
            var a = h.Slot(1, 10f);
            var b = h.Slot(2, 10f);
            Assert.AreNotEqual(a, b);
            Assert.AreEqual(-1, h.Slot(3, 10f), "no slot is taken over within a batch");
            h.Begin();
            Assert.AreEqual(a, h.Slot(1, 10.5f), "a chunk keeps its slot");
            Assert.AreEqual(-1, h.Slot(3, 10.5f), "chunk 2 may still be on its way (rebuilt half a second ago): its slot stays");
            Assert.AreEqual(-1, h.Peek(2), "a slot just given says nothing of its chunk yet: nobody reads it");
            h.Wrote(b);
            Assert.AreEqual(b, h.Peek(2), "once its chunk has written into it, it is read");
            h.Begin();
            Assert.AreEqual(-1, h.Slot(3, 13f, false), "and none is taken when taking is not allowed");
            Assert.AreEqual(b, h.Slot(3, 13f), "chunk 2 has come to rest: the least recently used slot is given up");
            Assert.AreEqual(-1, h.Peek(2), "… and chunk 2 is no longer remembered");
            h.Forget(3);
            h.Begin();
            Assert.AreEqual(b, h.Slot(4, 13.1f), "a forgotten chunk's slot is the first to go");
        }

        [Test]
        public void WhatAChunkWrote_IsWhatIsDrawn_OnlyOnceTheBatchIsOver()
        {
            using var h = new TerrainEaseHistory(Chunk, 2);
            h.Begin();
            var slot = h.Slot(5, 10f);
            var before = h.Which[slot];
            h.Wrote(slot);
            Assert.AreNotEqual(before, h.Which[slot], "the buffers change places");
            h.Wrote(-1); // a chunk without a slot wrote nothing
            h.Wrote(slot);
            Assert.AreEqual(before, h.Which[slot]);
        }
    }
}
