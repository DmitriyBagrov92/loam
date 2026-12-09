using System;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace Loam
{
    /// <summary>
    /// Finds rigid rock that lost every connection to anchored ground after an edit. Flood fill (Burst, 6-connected)
    /// inside a box around the edit: rock touching the box boundary, the bottom of the world, bedrock or the protected
    /// base column counts as anchored (conservative: the box bounds the cost). Every other rock component is an island.
    /// Granular ground is ignored here — the soil simulation already makes it fall.
    /// </summary>
    public sealed class IslandFinder : IDisposable
    {
        public const int Margin = 8;
        /// <summary>Bigger disconnected pieces are treated as anchored (they'd be a mountain, not a boulder).</summary>
        public const int MaxIslandCells = 6000;

        private readonly VoxelGrid _g;
        private NativeArray<byte> _granular;
        private NativeList<int> _cells;
        private NativeList<int2> _components;
        private NativeList<int> _cracked, _bound;
        // Scratch marks, one bit a cell, cleared after each use (only the bits that were set): a flood over bound ground
        // looks each cell up several times — a bit is cheaper than a hash.
        private NativeBitArray _seenBits, _crackedBits;
        private readonly int _bedrock;

        public IslandFinder(VoxelGrid grid, GroundPalette palette)
        {
            _g = grid;
            _bedrock = palette.BedrockIndex;
            _granular = new NativeArray<byte>(palette.Granular.Length, Allocator.Persistent);
            for (var i = 0; i < palette.Granular.Length; i++) _granular[i] = (byte)(palette.Granular[i] ? 1 : 0);
            _cells = new NativeList<int>(256, Allocator.Persistent);
            _components = new NativeList<int2>(8, Allocator.Persistent);
            _cracked = new NativeList<int>(16, Allocator.Persistent);
            _bound = new NativeList<int>(64, Allocator.Persistent);
            var cells = grid.SizeX * grid.SizeY * grid.SizeZ;
            _seenBits = new NativeBitArray(cells, Allocator.Persistent);
            _crackedBits = new NativeBitArray(cells, Allocator.Persistent);
        }

        public Vector2 ProtectCenter { get; set; }
        public float ProtectRadius { get; set; }

        /// <summary>World cell indices of all islands found by the last <see cref="Find"/>, grouped by <see cref="Components"/>.</summary>
        public NativeList<int> Cells => _cells;
        /// <summary>(start, count) into <see cref="Cells"/> per island.</summary>
        public NativeList<int2> Components => _components;

        /// <summary>
        /// Bound ground the last <see cref="Find"/> cracked off: crust standing free, with no ground behind it. Already
        /// unbound and loose in the grid; the host redraws these cells and wakes the soil there (they fall and slide).
        /// </summary>
        public NativeList<int> Cracked => _cracked;

        /// <summary>Searches the edit box (inclusive) plus <see cref="Margin"/>. Returns the number of islands.</summary>
        public int Find(Vector3Int editMin, Vector3Int editMax)
        {
            var min = new int3(math.max(0, editMin.x - Margin), math.max(0, editMin.y - Margin), math.max(0, editMin.z - Margin));
            var max = new int3(math.min(_g.SizeX - 1, editMax.x + Margin), math.min(_g.SizeY - 1, editMax.y + Margin),
                math.min(_g.SizeZ - 1, editMax.z + Margin));
            _cells.Clear();
            _components.Clear();
            _cracked.Clear();
            if (math.any(max < min)) return 0;
            // Bound ground reaching past the box would count as held by the box's edge. The box grows to take in the whole
            // of every bound piece it touches (and a cell around it, so what carries the piece is seen too).
            if (BoundGround)
            {
                var box = new NativeArray<int3>(2, Allocator.TempJob);
                box[0] = min;
                box[1] = max;
                _bound.Clear();
                new BoundBoxJob { Loose = _g.NativeLoose, Density = _g.NativeDensity, SizeX = _g.SizeX, SizeY = _g.SizeY, SizeZ = _g.SizeZ, Box = box, Bound = _bound, Seen = _seenBits }.Run();
                min = box[0];
                max = box[1];
                box.Dispose();
                new CrackJob
                {
                    Loose = _g.NativeLoose, Density = _g.NativeDensity, SizeX = _g.SizeX, SizeY = _g.SizeY, SizeZ = _g.SizeZ, Min = min, Max = max,
                    Candidates = _bound, Cracked = _cracked, CrackedBits = _crackedBits,
                }.Run();
            }

            new FloodJob
            {
                Density = _g.NativeDensity,
                Material = _g.NativeMaterial,
                Loose = _g.NativeLoose,
                Granular = _granular,
                Bedrock = (byte)_bedrock,
                SizeX = _g.SizeX, SizeZ = _g.SizeZ,
                Min = min, Max = max,
                ProtectCenter = new float2(ProtectCenter.x, ProtectCenter.y),
                ProtectRadiusSq = ProtectRadius * ProtectRadius,
                Cells = _cells,
                Components = _components,
            }.Run();
            return _components.Length;
        }

        /// <summary>The world may hold ground bound by the support spray (false = skip looking for it: a world never sprayed).</summary>
        public bool BoundGround { get; set; } = true;

        /// <summary>
        /// The support spray binds a crust: the glue holds grains to each other and to the ground behind them, a few
        /// centimetres deep. A crust with ground behind it holds (a glued wall, a pit's rim, a tunnel's roof, a block's
        /// corner, a sprayed roof); a crust standing free — a cell of it with no solid ground on the side it leans on: a
        /// sheet one cell thick, a ribbon, a post — cannot carry itself and cracks off: it is unbound and loose, and falls and
        /// slides with the soil. The side it leans on is where its solid neighbours are (the binary gradient over its six
        /// faces); none there, or a balanced one, is no backing at all; one cell thick sideways is a sheet, whatever it leans
        /// on (unless it lies on plain ground); a plate (thin only up and down) is left to the island search — and crust that cracked carries nothing: what leaned only on it
        /// cracks too, to the end of the piece. Crust backed by ground that holds
        /// (soil, rock, or bound ground that is itself backed — a wall two cells thick) stays.
        /// </summary>
        [BurstCompile]
        private struct CrackJob : IJob
        {
            public NativeArray<byte> Loose;
            [ReadOnly] public NativeArray<byte> Density;
            public int SizeX, SizeY, SizeZ;
            public int3 Min, Max;
            /// <summary>The bound cells to look at (the pieces the box touches).</summary>
            [ReadOnly] public NativeList<int> Candidates;
            public NativeList<int> Cracked;
            /// <summary>Scratch: all clear on entry, left clear.</summary>
            public NativeBitArray CrackedBits;

            private int Index(int x, int y, int z) => (y * SizeZ + z) * SizeX + x;

            /// <summary>Ground that can carry something: solid, and not crust that has cracked off.</summary>
            private bool Holds(int x, int y, int z)
            {
                if (x < 0 || y < 0 || z < 0 || x >= SizeX || y >= SizeY || z >= SizeZ) return false;
                var i = Index(x, y, z);
                return Density[i] >= VoxelGrid.Iso && !CrackedBits.IsSet(i);
            }

            /// <summary>Bound, still standing, and with nothing it leans on.</summary>
            private bool Cracks(int x, int y, int z)
            {
                if (x < Min.x || y < Min.y || z < Min.z || x > Max.x || y > Max.y || z > Max.z || y <= 1) return false;
                var i = Index(x, y, z);
                if ((Loose[i] & GroundFlags.Stable) == 0 || Density[i] < VoxelGrid.Iso || CrackedBits.IsSet(i)) return false;
                int xm = Holds(x - 1, y, z) ? 1 : 0, xp = Holds(x + 1, y, z) ? 1 : 0;
                int ym = Holds(x, y - 1, z) ? 1 : 0, yp = Holds(x, y + 1, z) ? 1 : 0;
                int zm = Holds(x, y, z - 1) ? 1 : 0, zp = Holds(x, y, z + 1) ? 1 : 0;
                if (xm + xp + ym + yp + zm + zp == 6) return false; // inside the ground
                // One cell thick across (air on both sides of it, sideways): a sheet, a ribbon, a post — however it leans on its
                // own kind, it does not stand. Only lying on plain ground (not bound: that holds by itself) it stays: a strip
                // of crust on the floor. (A slab, thin only up and down — a sprayed roof, a shelf — is a plate: it holds while
                // it is held, as any rigid ground; the island search decides.)
                var thin = (xm | xp) == 0 || (zm | zp) == 0;
                if (thin && !(ym == 1 && (Loose[Index(x, y - 1, z)] & GroundFlags.Stable) == 0)) return true;
                var g = new int3(xp - xm, yp - ym, zp - zm); // toward the ground it leans on
                if (g.x == 0 && g.z == 0 && (ym | yp) == 0) return false; // inside a plate
                return !math.any(g != 0) || !Holds(x + g.x, y + g.y, z + g.z);
            }

            public void Execute()
            {
                var queue = new NativeList<int3>(64, Allocator.Temp);
                for (var k = 0; k < Candidates.Length; k++)
                {
                    var i = Candidates[k];
                    int x = i % SizeX, z = i / SizeX % SizeZ, y = i / (SizeX * SizeZ);
                    if (!Cracks(x, y, z)) continue;
                    CrackedBits.Set(i, true);
                    queue.Add(new int3(x, y, z));
                }

                // What leaned only on cracked crust has nothing to lean on either: on to the end of the piece.
                for (var head = 0; head < queue.Length; head++)
                {
                    var p = queue[head];
                    for (var dz = -1; dz <= 1; dz++)
                    for (var dy = -1; dy <= 1; dy++)
                    for (var dx = -1; dx <= 1; dx++)
                    {
                        var q = p + new int3(dx, dy, dz);
                        if (!Cracks(q.x, q.y, q.z)) continue;
                        CrackedBits.Set(Index(q.x, q.y, q.z), true);
                        queue.Add(q);
                    }
                }

                for (var k = 0; k < queue.Length; k++)
                {
                    var p = queue[k];
                    var i = Index(p.x, p.y, p.z);
                    Loose[i] = (byte)((Loose[i] & ~GroundFlags.Stable) | GroundFlags.Loose);
                    Cracked.Add(i);
                    CrackedBits.Set(i, false);
                }

                queue.Dispose();
            }
        }

        /// <summary>
        /// Grows a box to the bounds of every piece of bound ground that has a cell inside it (pieces joined face to face),
        /// plus one cell. Gives up growing at <see cref="MaxIslandCells"/> bound cells (a piece that big stays held).
        /// </summary>
        [BurstCompile]
        private struct BoundBoxJob : IJob
        {
            [ReadOnly] public NativeArray<byte> Loose, Density;
            public int SizeX, SizeY, SizeZ;
            public NativeArray<int3> Box;
            /// <summary>Every bound cell of the pieces found (the crust to look over for cracks).</summary>
            public NativeList<int> Bound;
            /// <summary>Scratch: all clear on entry, left clear.</summary>
            public NativeBitArray Seen;

            public void Execute()
            {
                int3 min = Box[0], max = Box[1];
                var queue = new NativeList<int>(1024, Allocator.Temp);
                for (var y = min.y; y <= max.y; y++)
                for (var z = min.z; z <= max.z; z++)
                for (var x = min.x; x <= max.x; x++)
                {
                    var i = (y * SizeZ + z) * SizeX + x;
                    if ((Loose[i] & GroundFlags.Stable) == 0 || Density[i] < VoxelGrid.Iso || Seen.IsSet(i)) continue;
                    Seen.Set(i, true);
                    queue.Add(i);
                }

                int3 lo = new int3(int.MaxValue), hi = new int3(int.MinValue);
                for (var head = 0; head < queue.Length && queue.Length <= MaxIslandCells; head++)
                {
                    var i = queue[head];
                    var x = i % SizeX;
                    var z = i / SizeX % SizeZ;
                    var y = i / (SizeX * SizeZ);
                    lo = math.min(lo, new int3(x, y, z));
                    hi = math.max(hi, new int3(x, y, z));
                    for (var d = 0; d < 6; d++)
                    {
                        int nx = x + (d == 0 ? 1 : d == 1 ? -1 : 0), ny = y + (d == 2 ? 1 : d == 3 ? -1 : 0), nz = z + (d == 4 ? 1 : d == 5 ? -1 : 0);
                        if (nx < 0 || ny < 0 || nz < 0 || nx >= SizeX || ny >= SizeY || nz >= SizeZ) continue;
                        var n = (ny * SizeZ + nz) * SizeX + nx;
                        if ((Loose[n] & GroundFlags.Stable) == 0 || Density[n] < VoxelGrid.Iso || Seen.IsSet(n)) continue;
                        Seen.Set(n, true);
                        queue.Add(n);
                    }
                }

                Bound.AddRange(queue.AsArray());
                if (queue.Length <= MaxIslandCells)
                {
                    // Two cells of room: one for whatever carries the piece, one so the piece never touches the box's edge.
                    // (lo and hi start at the box itself, so a box with no bound ground in it only gains nothing.)
                    var any = queue.Length > 0;
                    Box[0] = math.max(any ? math.min(min, lo - 2) : min, int3.zero);
                    Box[1] = math.min(any ? math.max(max, hi + 2) : max, new int3(SizeX - 1, SizeY - 1, SizeZ - 1));
                }

                for (var k = 0; k < queue.Length; k++) Seen.Set(queue[k], false);
                queue.Dispose();
            }
        }

        public void Dispose()
        {
            if (_granular.IsCreated) _granular.Dispose();
            if (_cells.IsCreated) _cells.Dispose();
            if (_components.IsCreated) _components.Dispose();
            if (_cracked.IsCreated) _cracked.Dispose();
            if (_bound.IsCreated) _bound.Dispose();
            if (_seenBits.IsCreated) _seenBits.Dispose();
            if (_crackedBits.IsCreated) _crackedBits.Dispose();
        }

        [BurstCompile]
        private struct FloodJob : IJob
        {
            [ReadOnly] public NativeArray<byte> Density, Material, Loose, Granular;
            public byte Bedrock;
            public int SizeX, SizeZ;
            public int3 Min, Max;
            public float2 ProtectCenter;
            public float ProtectRadiusSq;
            public NativeList<int> Cells;
            public NativeList<int2> Components;

            private int World(int3 p) => (p.y * SizeZ + p.z) * SizeX + p.x;

            private bool Rigid(int w) => GroundFlags.IsRigid(Density[w], Loose[w], Granular[Material[w]] != 0);

            /// <summary>Solid ground that is not rigid (ordinary soil): it carries bound ground that rests on or against it.</summary>
            private bool Soil(int3 p)
            {
                if (p.x < 0 || p.y < 0 || p.z < 0 || p.x >= SizeX || p.z >= SizeZ) return false;
                var w = World(p);
                return Density[w] >= VoxelGrid.Iso && !Rigid(w);
            }

            /// <summary>Bound ground holds while soil carries it from below or from a side (not from above: that only weighs on it).</summary>
            private bool Carried(int3 p, int w) =>
                GroundFlags.IsStable(Loose[w]) && (Soil(p + new int3(0, -1, 0)) || Soil(p + new int3(1, 0, 0)) || Soil(p + new int3(-1, 0, 0))
                                                   || Soil(p + new int3(0, 0, 1)) || Soil(p + new int3(0, 0, -1)));

            public void Execute()
            {
                var dim = Max - Min + 1;
                var n = dim.x * dim.y * dim.z;
                var mark = new NativeArray<byte>(n, Allocator.Temp); // 1 = anchored, 2 = island
                var queue = new NativeList<int>(1024, Allocator.Temp);

                // Pass 1: anchors.
                for (var y = 0; y < dim.y; y++)
                for (var z = 0; z < dim.z; z++)
                for (var x = 0; x < dim.x; x++)
                {
                    var p = Min + new int3(x, y, z);
                    var w = World(p);
                    if (!Rigid(w)) continue;
                    var boundary = x == 0 || y == 0 || z == 0 || x == dim.x - 1 || y == dim.y - 1 || z == dim.z - 1;
                    var anchored = boundary || p.y <= 1 || Material[w] == Bedrock || Carried(p, w) ||
                                   (ProtectRadiusSq > 0f && math.distancesq(new float2(p.x, p.z), ProtectCenter) < ProtectRadiusSq);
                    if (!anchored) continue;
                    var l = (y * dim.z + z) * dim.x + x;
                    mark[l] = 1;
                    queue.Add(l);
                }

                Flood(ref queue, ref mark, dim, 1, default, false);

                // Pass 2: every unmarked rigid cell starts an island component.
                for (var l = 0; l < n; l++)
                {
                    if (mark[l] != 0) continue;
                    var p = Local(l, dim);
                    if (!Rigid(World(Min + p))) continue;
                    var start = Cells.Length;
                    mark[l] = 2;
                    queue.Clear();
                    queue.Add(l);
                    Flood(ref queue, ref mark, dim, 2, start, true);
                    var count = Cells.Length - start;
                    if (count > MaxIslandCells)
                    {
                        Cells.Resize(start, NativeArrayOptions.UninitializedMemory); // too big to be a boulder
                        continue;
                    }

                    Components.Add(new int2(start, count));
                }
            }

            private static int3 Local(int l, int3 dim)
            {
                var y = l / (dim.x * dim.z);
                var r = l - y * dim.x * dim.z;
                var z = r / dim.x;
                return new int3(r - z * dim.x, y, z);
            }

            private void Flood(ref NativeList<int> queue, ref NativeArray<byte> mark, int3 dim, byte tag, int start, bool collect)
            {
                for (var head = 0; head < queue.Length; head++)
                {
                    var l = queue[head];
                    var p = Local(l, dim);
                    if (collect) Cells.Add(World(Min + p));
                    for (var k = 0; k < 6; k++)
                    {
                        var q = p + (k == 0 ? new int3(1, 0, 0) : k == 1 ? new int3(-1, 0, 0) : k == 2 ? new int3(0, 1, 0)
                            : k == 3 ? new int3(0, -1, 0) : k == 4 ? new int3(0, 0, 1) : new int3(0, 0, -1));
                        if (math.any(q < 0) || math.any(q >= dim)) continue;
                        var ql = (q.y * dim.z + q.z) * dim.x + q.x;
                        if (mark[ql] != 0 || !Rigid(World(Min + q))) continue;
                        mark[ql] = tag;
                        queue.Add(ql);
                    }
                }
            }
        }
    }
}
