using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// A heap poured onto the ground goes into it as a game runs it — the ground the clods give back lies at its angle of
    /// repose, clods lying on loose ground hold it, the ground is drawn after every frame and the clods lie on it as drawn —
    /// and the ground under it does not shake: the drawn surface only ever goes one way while the heap goes in, it does
    /// not step up and back down again. (It did, 4–6 cm every frame, most of all as the last clods went in: the ground a
    /// clod gave back was laid by one measure of a column's height and the soil's creep took it away by another — the
    /// creep did not count the thin layer of loose ground on a column's top, so ground laid at its angle by the first was
    /// too steep for the second, and every frame some went in and some crept back out.) The clods lying in the heap do
    /// not rise and sink either: ground growing under them swallows them, it does not lift them.
    /// </summary>
    public class HeapGroundTests
    {
        private const byte Soil = 0, Clay = 1, Rock = 2;
        private const int N = 40, H = 30, Chunk = 16;
        private const float Cell = 0.5f, Dt = 1f / 30f;
        private readonly List<IDisposable> _made = new List<IDisposable>();

        [TearDown]
        public void TearDown()
        {
            foreach (var d in _made) d.Dispose();
            _made.Clear();
        }

        private LiveGround Ground(string terrain)
        {
            var palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 1 },
                new GroundMaterial { Name = "Clay", Hardness = 2, Color = Color.red, Granular = true, ReposeAngle = 48f, CohesionHeight = 3 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
                GroundMaterial.Bedrock(Color.black),
            });
            var grid = new VoxelGrid(N, H, N, Cell);
            for (var z = 0; z < N; z++)
            for (var x = 0; x < N; x++)
            {
                var dx = x - N * 0.5f;
                var dz = z - N * 0.5f;
                var top = terrain switch
                {
                    "slope" => 9f + (x - N / 2) / 3f, // one in three
                    "pit" => 12f - math.max(0f, 2.5f - math.sqrt(dx * dx + dz * dz) * 0.5f), // a bowl 1.25 m deep, 5 m across
                    _ => 12f,
                };
                grid.Surface[z * N + x] = top;
                for (var y = 0; y < H; y++)
                {
                    var i = grid.Index(x, y, z);
                    grid.Density[i] = VoxelGrid.SurfaceDensity(top, y);
                    grid.Material[i] = y < 2 ? Rock : top - y < 3f ? Soil : Clay;
                }
            }

            var ground = new LiveGround(grid, palette, 16384) { DepositsAtRepose = true, GrainsHoldGround = true };
            _made.Add(ground);
            _made.Add(grid);
            return ground;
        }

        /// <summary>Re-meshes the chunks whose cells changed after each frame, as a game does: the mesher writes the drawn ground.</summary>
        private sealed class Drawer : IDisposable
        {
            private readonly VoxelGrid _g;
            private readonly HashSet<int3> _dirty = new HashSet<int3>();
            private readonly List<int3> _list = new List<int3>();
            private readonly TerrainEaseHistory _noEase = new TerrainEaseHistory(Chunk, 0);
            private NativeArray<Color32> _colors;

            public Drawer(LiveGround ground)
            {
                _g = ground.Grid;
                _colors = new NativeArray<Color32>(new[] { new Color32(255, 200, 0, 255), new Color32(200, 0, 0, 255), new Color32(128, 128, 128, 255), new Color32(0, 0, 0, 255) },
                    Allocator.Persistent);
                ground.Changed += Mark;
                for (var y = 0; y < H; y += Chunk)
                for (var z = 0; z < N; z += Chunk)
                for (var x = 0; x < N; x += Chunk)
                    _dirty.Add(new int3(x, y, z));
                Draw();
            }

            /// <summary>A cell's density reaches the vertices of the cells round it, and those may sit in the next chunk.</summary>
            private void Mark(Vector3Int min, Vector3Int max)
            {
                var lo = math.max(new int3(min.x, min.y, min.z) - 1, 0) / Chunk;
                var hi = math.min(new int3(max.x, max.y, max.z) + 1, new int3(N, H, N) - 1) / Chunk;
                for (var y = lo.y; y <= hi.y; y++)
                for (var z = lo.z; z <= hi.z; z++)
                for (var x = lo.x; x <= hi.x; x++)
                    _dirty.Add(new int3(x, y, z) * Chunk);
            }

            public int Chunks;

            public void Draw()
            {
                if (_dirty.Count == 0) return;
                _list.Clear();
                _list.AddRange(_dirty);
                _dirty.Clear();
                Chunks += _list.Count;
                var origins = new NativeArray<int3>(_list.ToArray(), Allocator.TempJob);
                var counts = new NativeArray<int>(_list.Count, Allocator.TempJob);
                var bounds = new NativeArray<float3x2>(_list.Count, Allocator.TempJob);
                var data = Mesh.AllocateWritableMeshData(_list.Count);
                var noSlots = TerrainEaseHistory.NoneAround(_list.Count, Allocator.TempJob);
                new SurfaceNetsJob
                {
                    HistoryAround = noSlots, HistorySlots = noSlots, HistoryWhich = _noEase.Which, HistoryFrom = _noEase.From, HistoryTo = _noEase.To,
                    HistoryFromLook = _noEase.FromLook, HistoryToLook = _noEase.ToLook,
                    Vertex = _g.NativeVertex, Density = _g.NativeDensity, Material = _g.NativeMaterial, Loose = _g.NativeLoose, Detail = 1f, MaterialColors = _colors,
                    ChunkOrigins = origins, SizeX = N, SizeY = H, SizeZ = N, ChunkSize = Chunk, VoxelSize = Cell, Output = data, IndexCounts = counts, Bounds = bounds,
                }.Schedule(_list.Count, 1).Complete();
                data.Dispose();
                noSlots.Dispose();
                origins.Dispose();
                counts.Dispose();
                bounds.Dispose();
            }

            public void Dispose()
            {
                _noEase.Dispose();
                if (_colors.IsCreated) _colors.Dispose();
            }
        }

        /// <summary>What the eye would see of the ground and the clods on it while a heap goes in.</summary>
        private struct Shake
        {
            /// <summary>Steps of the drawn ground of a centimetre or more that went back the other way within four frames.</summary>
            public int Reversals;
            /// <summary>The worst such step back (m).</summary>
            public float WorstReversal;
            /// <summary>The drawn ground's travel beyond its net change (m, summed over the vertices): what went up and back down again.</summary>
            public float Jitter;
            /// <summary>Vertices that went and came back within four frames.</summary>
            public int Blinks;
            /// <summary>
            /// Columns whose ground went in and back out (or out and back in) within four frames by a grain's ground or more
            /// (<see cref="GranularSolver.UnitsPerGrain"/>, 1.6 cm of a column): laid and taken again. (Less is the soil's
            /// creep down a slope, a few units at a time — millimetres.)
            /// </summary>
            public int Churns;
            /// <summary>Steps of 2 mm or more of a clod that lay, up then down or down then up within four frames: shaking.</summary>
            public int Shakes, Looks;
            public float WorstShake;
            /// <summary>
            /// The same of clods awake but lying still in the heap (touching, slower than 0.3 m/s; steps of 2 mm to 5 cm):
            /// fidgeting — riders on clods going into the ground.
            /// </summary>
            public int Fidgets, StillLooks;
            public float WorstFidget;
            public int Frames, Chunks;
            public float Seconds, Millis;
            public string Where, ChurnWhere;
            /// <summary>The most a column's ground went back (units), however little.</summary>
            public int WorstChurn;

            public override string ToString() =>
                $"over {Seconds:F1} s ({Frames} frames, {Millis:F0} ms, {Chunks} chunk meshings): drawn ground stepped back {Reversals}× (worst {WorstReversal * 100f:F1} cm{Where}), "
                + $"travelled {Jitter * 100f:F0} cm more than it moved, vertices blinked {Blinks}×; ground went in and back out {Churns}×{ChurnWhere} (worst back {WorstChurn} units); clods that lay ({Looks} looks) shook {Shakes}× (worst {WorstShake * 100f:F1} cm), "
                + $"awake ones lying still ({StillLooks} looks) {Fidgets}× (worst {WorstFidget * 100f:F1} cm)";
        }

        private struct Clod
        {
            public float Height, LastStep;
            public int LastStepFrame;
        }

        private struct Column
        {
            public int Total, LastChange, LastChangeFrame;
        }

        private struct Track
        {
            public float Height, Start, Travel, LastStep;
            public int LastStepFrame, GoneFrame;
            public bool Has;
            public byte Density;
        }

        /// <summary>
        /// Pours <paramref name="cells"/> cells of soil as a hopper does — a stream over two seconds from 1.6 m — runs the
        /// ground frame by frame until it is at rest, drawing it after every frame, and watches the drawn ground round the
        /// heap and every clod that lies.
        /// </summary>
        private static Shake PourAndWatch(LiveGround ground, int cells, float limit = 40f)
        {
            var watch = new Shake { Where = string.Empty };
            var clock = System.Diagnostics.Stopwatch.StartNew();
            using var drawer = new Drawer(ground);
            var g = ground.Grid;
            var solver = ground.Grains;
            var mid = N / 2;
            var surface = g.Surface[mid * N + mid] * Cell;
            const int pourFrames = 60;
            var perFrame = cells * 255 / pourFrames;
            const int reach = 10;
            int x0 = mid - reach, z0 = mid - reach, y0 = 4, side = 2 * reach + 1, up = H - 8;
            var tracks = new Track[side * side * up];
            var columns = new int[side * side];
            var columnWas = new Column[side * side];
            var lay = new Dictionary<int, Clod>();
            var layNow = new Dictionary<int, Clod>();
            var names = new HashSet<int>();
            var next = 1;
            var frame = 0;
            for (; frame < limit / Dt; frame++)
            {
                if (frame < pourFrames)
                    Assert.AreEqual(0, solver.EmitVolume(new Vector3(mid * Cell, surface + 1.6f, mid * Cell), new Vector3(0.35f, 0.1f, 0.35f), Vector3.zero, 0.3f, Soil,
                        perFrame, 0, 0), "the pour found room");
                ground.Step(Dt);
                drawer.Draw();

                // The drawn ground round the heap.
                var vertex = g.NativeVertex;
                Array.Clear(columns, 0, columns.Length);
                for (var y = 0; y < up; y++)
                for (var z = 0; z < side; z++)
                for (var x = 0; x < side; x++)
                {
                    var cell = g.Index(x0 + x, y0 + y, z0 + z);
                    var packed = vertex[cell];
                    ref var t = ref tracks[(y * side + z) * side + x];
                    var d = g.Density[cell];
                    t.Density = d;
                    columns[z * side + x] += d;
                    var has = (packed & VoxelGrid.HasVertex) != 0;
                    if (!has)
                    {
                        if (t.Has) t.GoneFrame = frame;
                        if (t.Has) watch.Jitter += t.Travel - math.abs(t.Height - t.Start);
                        t.Has = false;
                        continue;
                    }

                    var h = (y0 + y + 0.5f + (sbyte)((packed >> 8) & 0xFF) * VoxelGrid.VertexUnit) * Cell;
                    if (!t.Has)
                    {
                        if (t.GoneFrame > 0 && frame - t.GoneFrame <= 4) watch.Blinks++;
                        t.Has = true;
                        t.Height = t.Start = h;
                        t.Travel = 0f;
                        t.LastStepFrame = -100;
                        continue;
                    }

                    var step = h - t.Height;
                    t.Travel += math.abs(step);
                    t.Height = h;
                    if (math.abs(step) < 0.01f) continue;
                    if (frame - t.LastStepFrame <= 4 && math.sign(step) != math.sign(t.LastStep))
                    {
                        watch.Reversals++;
                        var back = math.min(math.abs(step), math.abs(t.LastStep));
                        if (back > watch.WorstReversal)
                        {
                            watch.WorstReversal = back;
                            watch.Where = $" at cell ({x0 + x},{y0 + y},{z0 + z}), {frame * Dt:F2} s";
                        }
                    }

                    t.LastStep = step;
                    t.LastStepFrame = frame;
                }

                // The ground in each column round the heap: it only ever grows (ground laid and taken back out again, or
                // taken out and laid back, churns). (Ground in a column settling into the part-filled cell under it moves
                // within the column: the surface does not step back.)
                for (var k = 0; k < columns.Length; k++)
                {
                    ref var c = ref columnWas[k];
                    if (frame > 0 && columns[k] != c.Total)
                    {
                        var change = columns[k] - c.Total;
                        var back = math.min(math.abs(change), math.abs(c.LastChange));
                        if (frame - c.LastChangeFrame <= 4 && math.sign(change) != math.sign(c.LastChange))
                        {
                            watch.WorstChurn = math.max(watch.WorstChurn, back);
                            if (back >= GranularSolver.UnitsPerGrain)
                            {
                                watch.Churns++;
                                watch.ChurnWhere = $" (column ({x0 + k % side},{z0 + k / side}) {c.LastChange:+0;-0} then {change:+0;-0} at {frame * Dt:F2} s)";
                            }
                        }

                        c.LastChange = change;
                        c.LastChangeFrame = frame;
                    }

                    c.Total = columns[k];
                }

                // The clods that lie, each by a name of its own (kept in a field the solver does not use for ground in flight).
                layNow.Clear();
                names.Clear();
                var all = solver.Particles;
                for (var i = 0; i < solver.Count; i++)
                {
                    var p = all[i];
                    if (p.Kind != GranularSolver.Mass && p.Kind != GranularSolver.Settle) continue;
                    var name = (int)p.From.x;
                    if (name == 0 || !names.Add(name))
                    {
                        name = next++;
                        names.Add(name);
                        p.From = new float3(name, 0, 0);
                        all[i] = p;
                    }

                    var lies = (p.Flags & GranularSolver.FlagAsleep) != 0 || (p.Kind == GranularSolver.Settle && (p.Flags & GranularSolver.FlagLanded) != 0);
                    var still = !lies && p.Kind == GranularSolver.Mass && (p.Flags & GranularSolver.FlagContact) != 0 && math.lengthsq(p.Velocity) < 0.3f * 0.3f;
                    if (!lies && !still) continue;
                    var y = solver.Instances[i].Position.y;
                    if (!lay.TryGetValue(name, out var was))
                    {
                        layNow[name] = new Clod { Height = y, LastStepFrame = -100 };
                        continue;
                    }

                    if (lies) watch.Looks++;
                    else watch.StillLooks++;
                    var now = was;
                    var step = y - was.Height;
                    if (math.abs(step) >= 0.002f && (lies || math.abs(step) <= 0.05f))
                    {
                        if (frame - was.LastStepFrame <= 4 && math.sign(step) != math.sign(was.LastStep))
                        {
                            var back = math.min(math.abs(step), math.abs(was.LastStep));
                            if (lies)
                            {
                                watch.Shakes++;
                                watch.WorstShake = math.max(watch.WorstShake, back);
                            }
                            else
                            {
                                watch.Fidgets++;
                                watch.WorstFidget = math.max(watch.WorstFidget, back);
                            }
                        }

                        now.LastStep = step;
                        now.LastStepFrame = frame;
                    }

                    now.Height = y;
                    layNow[name] = now;
                }

                (lay, layNow) = (layNow, lay);
                if (frame >= pourFrames && !ground.Moving) break;
            }

            foreach (var t in tracks)
                if (t.Has) watch.Jitter += t.Travel - math.abs(t.Height - t.Start);
            watch.Frames = frame;
            watch.Seconds = frame * Dt;
            watch.Chunks = drawer.Chunks;
            watch.Millis = clock.ElapsedMilliseconds;
            Assert.IsFalse(ground.Moving, "the ground came to rest: " + watch);
            Assert.AreEqual(0, ground.NoRoom, "no ground was lost");
            return watch;
        }

        [TestCase("flat", 16)]
        [TestCase("slope", 16)]
        [TestCase("pit", 16)]
        public void APouredHeap_GoesInWithoutShakingTheGround(string terrain, int cells)
        {
            var ground = Ground(terrain);
            var watch = PourAndWatch(ground, cells);
            var report = $"{cells} cells poured on the {terrain}, {watch}";
            Debug.Log("[HeapGround] " + report);
            Assert.AreEqual(0, watch.Churns, "no ground was laid and taken back out again: " + report);
            // What is left is the mesher's own: a corner of the grid that the rising ground passes changes which cells the
            // surface crosses, and the smoothed vertices near it step by a centimetre or two (eased away by TerrainEase).
            Assert.Less(watch.Reversals, 40, "the drawn ground under the heap only went one way: " + report);
            Assert.Less(watch.WorstReversal, 0.05f, "and no step it took back was over 5 cm: " + report);
            Assert.Greater(watch.Looks, 3000, "clods were watched as they lay: " + report);
            Assert.Less(watch.Shakes, 10, "the clods that lay did not shake: " + report);
            Assert.Less(watch.WorstShake, 0.005f, "not by 5 mm or more: " + report);
            // Those lying still awake were not lifted by the ground growing under them and let down again (400–470 times
            // while the ground lifted them, 70–170 since it swallows them).
            Assert.Less(watch.Fidgets, 250, "the clods lying still in the heap did not rise and sink: " + report);
        }
    }
}
