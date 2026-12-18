using System;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace Loam
{
    /// <summary>
    /// A set of cells of the grid: a bit for every cell. Adding a cell is a few instructions, and the cells come out in
    /// the order of their numbers — bottom layers first — with nothing to sort. (It was a hash table, read out and
    /// sorted every tick; waking cells was most of what a tick cost.)
    /// </summary>
    internal unsafe struct CellSet : IDisposable
    {
        [NativeDisableContainerSafetyRestriction] private NativeArray<ulong> _bits;
        [NativeDisableContainerSafetyRestriction] private NativeArray<int> _count;

        public CellSet(int cells, Allocator allocator)
        {
            _bits = new NativeArray<ulong>((cells + 63) >> 6, allocator);
            _count = new NativeArray<int>(1, allocator);
        }

        public bool IsCreated => _bits.IsCreated;
        public int Count => _count[0];
        public bool IsEmpty => _count[0] == 0;
        public int Words => _bits.Length;
        public ulong Word(int w) => _bits[w];

        public void Add(int cell)
        {
            var w = cell >> 6;
            var bit = 1UL << (cell & 63);
            var was = _bits[w];
            if ((was & bit) != 0) return;
            _bits[w] = was | bit;
            _count[0]++;
        }

        public bool Contains(int cell) => (_bits[cell >> 6] & (1UL << (cell & 63))) != 0;

        public void Clear()
        {
            UnsafeUtility.MemClear(_bits.GetUnsafePtr(), (long)_bits.Length * sizeof(ulong));
            _count[0] = 0;
        }

        /// <summary>Takes everything out of <paramref name="other"/> into this set (which is emptied first).</summary>
        public void TakeFrom(ref CellSet other)
        {
            UnsafeUtility.MemCpy(_bits.GetUnsafePtr(), other._bits.GetUnsafePtr(), (long)_bits.Length * sizeof(ulong));
            _count[0] = other._count[0];
            other.Clear();
        }

        /// <summary>The cells in the set, in the order of their numbers.</summary>
        public NativeArray<int> ToArray(Allocator allocator)
        {
            var cells = new NativeArray<int>(_count[0], allocator, NativeArrayOptions.UninitializedMemory);
            var n = 0;
            for (var w = 0; w < _bits.Length; w++)
            for (var bits = _bits[w]; bits != 0; bits &= bits - 1)
                cells[n++] = (w << 6) + math.tzcnt(bits);
            return cells;
        }

        public void Dispose()
        {
            if (_bits.IsCreated) _bits.Dispose();
            if (_count.IsCreated) _count.Dispose();
        }
    }

    /// <summary>Something visible happened in the soil: a crack before a collapse, or ground starting to pour.</summary>
    public struct SoilEvent
    {
        public float3 Position; // voxel units
        public byte Material;
        public byte Kind; // 0 = crack (about to give way), 1 = pour (mass moving)
    }

    /// <summary>Ground that left the voxels to move as grains (hybrid soil: <see cref="GranularSolver"/>).</summary>
    public struct SoilEmit
    {
        public int Cell;
        public byte Material;
        public int Units;
        public float3 Direction; // unit-ish: down for a fall, toward the lower neighbour for a slide
        public byte Fall;        // 1 = whole cell dropped (fill the cell), 0 = slid off its top
    }

    /// <summary>
    /// Granular ground (soil, clay, any "Loose" rubble) on the voxel density field. Burst, mass-conserving,
    /// active-set only (like <see cref="LiquidField"/>): cells sleep until an edit wakes them.
    /// Per tick, bottom-up:
    /// <list type="number">
    /// <item>Unsupported ground (gap below) cracks, waits a short, cohesion-dependent delay, then falls.</item>
    /// <item>A surface cell higher than a neighbour column by more than max(tan(repose), cohesion) slides toward it
    /// (continuous column heights: full cells + the fractional top cell), so piles settle at their angle of repose.</item>
    /// </list>
    /// Rigid rock never moves here (disconnected rock is handled as boulders).
    /// Hybrid mode (<see cref="ParticleBudget"/> &gt; 0): visible falls and slides don't pour density into the next cell —
    /// the ground leaves the grid as <see cref="Emits"/> and the caller turns it into grains that tumble, pile up and
    /// are absorbed back. Small transfers (surface fuzz, compaction) and anything over budget stay cellular.
    /// </summary>
    public sealed class SoilSimulation : IDisposable
    {
        public const int MaxCellsPerTick = 40000;
        /// <summary>How many levels down the column beside it a surface cell looks for the ground it would slide onto.</summary>
        public const int SlideReach = 8;

        private readonly VoxelGrid _g;
        private CellSet _active, _work;
        private NativeParallelHashMap<int, float> _pending;
        private NativeList<int> _changed;
        private NativeList<SoilEvent> _events;
        private NativeList<SoilEmit> _emits;
        private NativeArray<int> _budget;
        private NativeArray<long> _spilled;
        private NativeArray<byte> _granular;
        private NativeArray<float> _reposeTan;
        private NativeArray<byte> _cohesion;
        private uint _tick;

        public SoilSimulation(VoxelGrid grid, GroundPalette palette)
        {
            _g = grid;
            _active = new CellSet(grid.Length, Allocator.Persistent);
            _work = new CellSet(grid.Length, Allocator.Persistent);
            _held = new CellSet(grid.Length, Allocator.Persistent);
            _pending = new NativeParallelHashMap<int, float>(1024, Allocator.Persistent);
            _changed = new NativeList<int>(1 << 14, Allocator.Persistent);
            _events = new NativeList<SoilEvent>(256, Allocator.Persistent);
            _emits = new NativeList<SoilEmit>(256, Allocator.Persistent);
            _budget = new NativeArray<int>(1, Allocator.Persistent);
            _spilled = new NativeArray<long>(1, Allocator.Persistent);
            var n = palette.Hardness.Length;
            _granular = new NativeArray<byte>(n, Allocator.Persistent);
            _reposeTan = new NativeArray<float>(n, Allocator.Persistent);
            _cohesion = new NativeArray<byte>(n, Allocator.Persistent);
            for (var i = 0; i < n; i++)
            {
                _granular[i] = (byte)(palette.Granular[i] ? 1 : 0);
                _reposeTan[i] = palette.ReposeTan[i];
                _cohesion[i] = (byte)Mathf.Clamp(palette.Cohesion[i], 0, 255);
            }
        }

        /// <summary>XZ (voxel units) of the base foundation, never moved.</summary>
        public Vector2 ProtectCenter { get; set; }
        public float ProtectRadius { get; set; }

        /// <summary>
        /// How many cells the next <see cref="Step"/> looks at — the ground round the columns a solid box let go of since
        /// the last step among them (<see cref="VoxelGrid.SetSolids"/>: woken as this is read). A host steps the soil while
        /// this is above 0. (They were woken only inside a step: a host that skipped the step while no cell was awake never
        /// woke them, and the ground a belt had held back stood as a wall after the belt went.)
        /// </summary>
        public int ActiveCount
        {
            get
            {
                WakeFreed();
                return _active.Count;
            }
        }

        /// <summary>
        /// Density units that have slid out of the field over its edge since this simulation was made (the edge strip is
        /// never simulated: ground sliding into it leaves the field). What a host counts to see that no ground is lost.
        /// </summary>
        public long SpilledUnits => _spilled[0];
        public NativeList<int> Changed => _changed;
        public NativeList<SoilEvent> Events => _events;
        /// <summary>Ground that left the grid as grains this tick (hybrid mode).</summary>
        public NativeList<SoilEmit> Emits => _emits;
        /// <summary>Density units that may turn into grains next tick (0 = classic cellular soil).</summary>
        public int ParticleBudget { get; set; }
        /// <summary>Smallest transfer that becomes grains (smaller ones stay cellular).</summary>
        public int MinEmitUnits { get; set; } = 40;

        /// <summary>The columns a solid box let go of, taken from the grid (<see cref="WakeFreed"/>).</summary>
        private readonly System.Collections.Generic.List<int> _freed = new System.Collections.Generic.List<int>();

        /// <summary>
        /// The columns a solid box no longer holds down (it moved or went: <see cref="VoxelGrid.SetSolids"/>) are looked at
        /// again, round their ground's top: ground it held back may slide now.
        /// </summary>
        private void WakeFreed()
        {
            _g.TakeFreed(_freed);
            for (var k = 0; k < _freed.Count; k++)
            {
                var x = _freed[k] % _g.SizeX;
                var z = _freed[k] / _g.SizeX;
                var top = _g.SizeY - 2;
                while (top > 1 && _g.Density[_g.Index(x, top, z)] < VoxelGrid.Iso) top--;
                ActivateRegion(new Vector3Int(x - 1, top - 1, z - 1), new Vector3Int(x + 1, top + 2, z + 1));
            }

            _freed.Clear();
        }

        /// <summary>Wakes every non-empty cell in the inclusive, clamped region.</summary>
        public void ActivateRegion(Vector3Int min, Vector3Int max)
        {
            var x0 = Mathf.Max(1, min.x); var x1 = Mathf.Min(_g.SizeX - 2, max.x);
            var y0 = Mathf.Max(1, min.y); var y1 = Mathf.Min(_g.SizeY - 2, max.y);
            var z0 = Mathf.Max(1, min.z); var z1 = Mathf.Min(_g.SizeZ - 2, max.z);
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
            {
                var i = _g.Index(x, y, z);
                if (_g.Density[i] > 0) _active.Add(i);
            }
        }

        public void Activate(int index)
        {
            if (_g.Density[index] > 0) _active.Add(index);
        }

        /// <summary>Wakes each of these cells, as <see cref="Activate(int)"/> does (in Burst: a step's deposits touch a thousand).</summary>
        public void Activate(NativeArray<int> cells)
        {
            if (cells.Length == 0) return;
            new ActivateJob { Density = _g.NativeDensity, Active = _active, Cells = cells }.Run();
        }

        [BurstCompile]
        private struct ActivateJob : IJob
        {
            [ReadOnly] public NativeArray<byte> Density;
            public CellSet Active;
            [ReadOnly] public NativeArray<int> Cells;

            public void Execute()
            {
                for (var k = 0; k < Cells.Length; k++)
                {
                    var i = Cells[k];
                    if (Density[i] > 0) Active.Add(i);
                }
            }
        }

        /// <summary>
        /// The ground in this box of cells (inclusive) was changed from outside — dug, blasted, poured in: wakes it and
        /// every cell whose rules read it (a cell further out sideways, one level lower, <see cref="SlideReach"/> levels
        /// higher). Use this after an edit; <see cref="ActivateRegion"/> wakes exactly the box it is given.
        /// </summary>
        public void ActivateAround(Vector3Int min, Vector3Int max) =>
            ActivateRegion(min - new Vector3Int(1, 1, 1), max + new Vector3Int(1, SlideReach, 1));

        /// <summary>
        /// Wakes only ground that has been disturbed in this box (inclusive) — loose ground: what was moved, poured or
        /// broken up — and what stands right round it; untouched ground sleeps on. For a host that has loaded a grid
        /// without the simulation's state (<see cref="Restore"/> is the better way): waking every cell instead
        /// (<see cref="ActivateRegion"/>) judges, for the first time, ground that held only because nothing had ever
        /// touched it — the roof of a buried cavity, a steep natural bank — and brings it down.
        /// </summary>
        public int ActivateDisturbed(Vector3Int min, Vector3Int max)
        {
            var x0 = Mathf.Max(1, min.x); var x1 = Mathf.Min(_g.SizeX - 2, max.x);
            var y0 = Mathf.Max(1, min.y); var y1 = Mathf.Min(_g.SizeY - 2, max.y);
            var z0 = Mathf.Max(1, min.z); var z1 = Mathf.Min(_g.SizeZ - 2, max.z);
            var woken = 0;
            int stride = _g.SizeX * _g.SizeZ, sx = _g.SizeX;
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
            {
                var i = _g.Index(x, y, z);
                if (_g.Density[i] == 0 || (_g.Loose[i] & GroundFlags.Loose) == 0) continue;
                woken++;
                _active.Add(i);
                // …and the cells right round it: ground lying against moved ground is judged with it.
                for (var dy = -1; dy <= 1; dy++)
                {
                    var b = i + dy * stride;
                    if (_g.Density[b] > 0) _active.Add(b);
                    if (_g.Density[b - 1] > 0) _active.Add(b - 1);
                    if (_g.Density[b + 1] > 0) _active.Add(b + 1);
                    if (_g.Density[b - sx] > 0) _active.Add(b - sx);
                    if (_g.Density[b + sx] > 0) _active.Add(b + sx);
                }
            }

            return woken;
        }

        // ------------------------------------------------------------------ saving

        private const uint StateMagic = 0x4C534F31; // "LSO1"

        /// <summary>
        /// What the simulation knows beyond the grid — which cells are awake, which cracks are waiting to give way and
        /// when — as bytes to keep with a saved grid. Restored (<see cref="Restore"/>), the ground goes on exactly as it
        /// was: what was moving moves, what lay still lies still. <paramref name="time"/>: the clock <see cref="Step"/> is given.
        /// </summary>
        public byte[] Capture(float time)
        {
            // (In the order of the cells: the same state is the same bytes, whatever order the tables hold it in.)
            var active = _active.ToArray(Allocator.Temp);
            var keys = _pending.GetKeyArray(Allocator.Temp);
            keys.Sort();
            using var stream = new System.IO.MemoryStream(36 + active.Length * 4 + keys.Length * 8);
            using var w = new System.IO.BinaryWriter(stream);
            w.Write(StateMagic);
            w.Write(_g.SizeX); w.Write(_g.SizeY); w.Write(_g.SizeZ);
            w.Write(_tick);
            w.Write(time);
            w.Write(active.Length);
            for (var k = 0; k < active.Length; k++) w.Write(active[k]);
            w.Write(keys.Length);
            for (var k = 0; k < keys.Length; k++)
            {
                w.Write(keys[k]);
                w.Write(_pending[keys[k]]); // by the clock written above: the clock after a load may be another one
            }

            w.Flush();
            active.Dispose();
            keys.Dispose();
            return stream.ToArray();
        }

        /// <summary>
        /// Puts back what <see cref="Capture"/> took (over the same grid, loaded the way it was saved). False — and
        /// nothing is changed — when the bytes are not a state of a grid this size.
        /// </summary>
        public bool Restore(byte[] state, float time)
        {
            if (state == null || state.Length < 32) return false;
            try
            {
                using var r = new System.IO.BinaryReader(new System.IO.MemoryStream(state));
                if (r.ReadUInt32() != StateMagic) return false;
                if (r.ReadInt32() != _g.SizeX || r.ReadInt32() != _g.SizeY || r.ReadInt32() != _g.SizeZ) return false;
                var tick = r.ReadUInt32();
                var saved = r.ReadSingle();
                if (float.IsNaN(saved) || float.IsInfinity(saved)) return false;
                var cells = _g.Length;
                var activeCount = r.ReadInt32();
                if (activeCount < 0 || (long)activeCount * 4 > state.Length) return false;
                var active = new int[activeCount];
                for (var k = 0; k < activeCount; k++)
                {
                    active[k] = r.ReadInt32();
                    if (active[k] < 0 || active[k] >= cells) return false;
                }

                var pendingCount = r.ReadInt32();
                if (pendingCount < 0 || (long)pendingCount * 8 > state.Length) return false;
                var pendingCell = new int[pendingCount];
                var pendingIn = new float[pendingCount];
                for (var k = 0; k < pendingCount; k++)
                {
                    pendingCell[k] = r.ReadInt32();
                    pendingIn[k] = r.ReadSingle();
                    if (pendingCell[k] < 0 || pendingCell[k] >= cells || float.IsNaN(pendingIn[k]) || float.IsInfinity(pendingIn[k])) return false;
                }

                _tick = tick;
                _active.Clear();
                _pending.Clear();
                for (var k = 0; k < activeCount; k++) _active.Add(active[k]);
                // (The same clock: the very moments that were saved. Another clock: as long from now as they were then.)
                for (var k = 0; k < pendingCount; k++) _pending.TryAdd(pendingCell[k], time == saved ? pendingIn[k] : time + (pendingIn[k] - saved));
                return true;
            }
            catch (System.IO.EndOfStreamException)
            {
                return false;
            }
        }

        private CellSet _held;

        /// <summary>One tick at <paramref name="time"/> seconds. Results in <see cref="Changed"/>, <see cref="Events"/>.</summary>
        public void Step(float time) => Step(time, null);

        /// <summary>
        /// One tick at <paramref name="time"/> seconds, with the grains of <paramref name="grains"/> lying on the ground:
        /// loose ground a grain lies on does not slide at its angle of repose — the weight on it holds it (as the ground
        /// under a heap is held by the heap). The ground a heap hands back from its bottom then stays where it was handed
        /// over, under the grains still lying on it; slid about at every hand-over, it heaved the heap's grains up and let
        /// them drop several times a second. Once the grains are gone it slides as it must.
        /// </summary>
        public void Step(float time, GranularSolver grains)
        {
            _changed.Clear();
            _events.Clear();
            _emits.Clear();
            WakeFreed();
            if (_active.IsEmpty) return;
            _budget[0] = ParticleBudget;
            _tick++;
            _held.Clear();
            var held = grains != null && grains.MarkLying(_held);
            new SoilStepJob
            {
                Density = _g.NativeDensity,
                Material = _g.NativeMaterial,
                Loose = _g.NativeLoose,
                LiquidType = _g.NativeLiquidType,
                LiquidAmount = _g.NativeLiquidAmount,
                Granular = _granular,
                ReposeTan = _reposeTan,
                Cohesion = _cohesion,
                Active = _active,
                Pending = _pending,
                Work = _work,
                Changed = _changed,
                Events = _events,
                Emits = _emits,
                Budget = _budget,
                Spilled = _spilled,
                MinEmit = math.max(1, MinEmitUnits),
                Hybrid = ParticleBudget > 0,
                SizeX = _g.SizeX, SizeY = _g.SizeY, SizeZ = _g.SizeZ,
                Time = time,
                Tick = _tick,
                ProtectCenter = new float2(ProtectCenter.x, ProtectCenter.y),
                ProtectRadiusSq = ProtectRadius * ProtectRadius,
                Held = _held,
                AnyHeld = held,
                Ceiling = _g.NativeCeiling,
                HasCeiling = _g.HasCeiling,
            }.Run();
        }

        public void Dispose()
        {
            if (_active.IsCreated) _active.Dispose();
            if (_pending.IsCreated) _pending.Dispose();
            if (_work.IsCreated) _work.Dispose();
            if (_held.IsCreated) _held.Dispose();
            if (_spilled.IsCreated) _spilled.Dispose();
            if (_changed.IsCreated) _changed.Dispose();
            if (_events.IsCreated) _events.Dispose();
            if (_emits.IsCreated) _emits.Dispose();
            if (_budget.IsCreated) _budget.Dispose();
            if (_granular.IsCreated) _granular.Dispose();
            if (_reposeTan.IsCreated) _reposeTan.Dispose();
            if (_cohesion.IsCreated) _cohesion.Dispose();
        }

        [BurstCompile]
        private struct SoilStepJob : IJob
        {
            public NativeArray<byte> Density, Material, Loose, LiquidType, LiquidAmount;
            [ReadOnly] public NativeArray<byte> Granular, Cohesion;
            [ReadOnly] public NativeArray<float> ReposeTan;
            public CellSet Active, Work;
            public NativeParallelHashMap<int, float> Pending;
            public NativeList<int> Changed;
            public NativeList<SoilEvent> Events;
            public NativeList<SoilEmit> Emits;
            public NativeArray<int> Budget;
            public NativeArray<long> Spilled;
            public int MinEmit;
            /// <summary>Grains carry the visible falls and slides (the game); what stays cellular then only creeps.</summary>
            public bool Hybrid;
            public int SizeX, SizeY, SizeZ;
            public float Time;
            public uint Tick;
            public float2 ProtectCenter;
            public float ProtectRadiusSq;
            /// <summary>Cells grains lie on (<see cref="GranularSolver.MarkLying"/>): they do not slide while held.</summary>
            public CellSet Held;
            public bool AnyHeld;
            /// <summary><see cref="VoxelGrid.NativeCeiling"/>: no column creeps up into a solid box.</summary>
            [ReadOnly] public NativeArray<float> Ceiling;
            public bool HasCeiling;

            private const int Iso = VoxelGrid.Iso;
            private const int Margin = VoxelEditor.EdgeMargin;
            private const int MaxEvents = 96;
            /// <summary>The most a cellular slide moves in one tick (density units; 255 = a 0.5 m cell, so 2 cm).</summary>
            private const int CreepUnits = 10;

            /// <summary>
            /// How much steeper than its angle a slope must stand before it creeps (cells of rise): ground laid at its angle
            /// rounds to a unit, and must never be taken back for that.
            /// </summary>
            private const float Slack = 4f / 255f;
            /// <summary>The smallest slide that leaves the grid as grains (density units to move in one tick).</summary>
            private const int SlumpUnits = 128;
            /// <summary>How many levels down the column beside it a surface cell looks for the ground it would slide onto.</summary>
            private const int SlideReach = SoilSimulation.SlideReach;

            private int Stride => SizeX * SizeZ;

            private bool IsGranular(int i) => GroundFlags.IsGranular(Loose[i], Granular[Material[i]] != 0);

            /// <summary>Can ground pour into this cell? Air, or granular ground that isn't full.</summary>
            private bool Accepts(int i) => Density[i] < Iso || (Density[i] < 255 && IsGranular(i));

            private float Repose(int i) => (Loose[i] & GroundFlags.Loose) != 0 && Granular[Material[i]] == 0 ? GroundPalette.RubbleReposeTan : ReposeTan[Material[i]];

            public void Execute()
            {
                // Stale cracks (cells that emptied meanwhile) are dropped only when the table gets huge; clearing it routinely
                // would restart every crack timer and leave ground hanging forever.
                if (Pending.Count() > 1 << 18) Pending.Clear();
                // What was awake is this tick's work; what the work wakes is the next tick's. The cells come in the order
                // of their numbers — Y-major: bottom layers first, so a falling column moves in one tick.
                Work.TakeFrom(ref Active);
                var left = MaxCellsPerTick;
                for (var w = 0; w < Work.Words; w++)
                for (var bits = Work.Word(w); bits != 0; bits &= bits - 1)
                {
                    var i = (w << 6) + math.tzcnt(bits);
                    if (left > 0)
                    {
                        left--;
                        Process(i);
                    }
                    else Active.Add(i); // over budget: next tick
                }
            }

            private void Process(int i)
            {
                var d = Density[i];
                if (d == 0 || !IsGranular(i)) return;
                // Soft surface voxels of untouched ground (the generator's smooth density gradient) are not "loose dirt":
                // letting them settle made the whole surface ripple like liquid after the first dig.
                if (d < Iso && (Loose[i] & GroundFlags.Loose) == 0) return;
                var y = i / Stride;
                var rem = i - y * Stride;
                var z = rem / SizeX;
                var x = rem - z * SizeX;
                if (y < 1 || x < Margin || z < Margin || x >= SizeX - Margin || z >= SizeZ - Margin) return;
                if (ProtectRadiusSq > 0f && math.distancesq(new float2(x, z), ProtectCenter) < ProtectRadiusSq) return;

                // 1) A real gap below (air, not just a soft surface voxel) → crack, short delay (cohesive ground hangs on
                //    a little longer), then fall. Ground resting on ground never "compacts" — that made the natural
                //    surface ripple like liquid around the first dig.
                var below = i - Stride;
                var looseOnLoose = Loose[i] != 0 && Loose[below] == GroundFlags.Loose && Density[below] < 255; // moved ground compacts
                if (Density[below] < Iso || looseOnLoose)
                {
                    if (d >= Iso && Density[below] < Iso) // only visible ground over a real gap cracks first
                    {
                        if (!Pending.TryGetValue(i, out var at))
                        {
                            var hash = math.hash(new uint2((uint)i, Tick));
                            var delay = 0.12f + Cohesion[Material[i]] * 0.12f + (hash & 255) / 255f * 0.25f;
                            if ((Loose[i] & GroundFlags.Loose) != 0) delay *= 0.3f;
                            Pending.TryAdd(i, Time + delay);
                            if (d >= Iso) Emit(x, y, z, 0, Material[i]); // only visible ground "cracks" (no event for surface fuzz)
                            Active.Add(i);
                            return;
                        }

                        if (Time < at)
                        {
                            Active.Add(i);
                            return;
                        }

                        Pending.Remove(i);
                    }

                    // Hybrid: a visible cell over a real gap drops out of the grid as grains; the cell above is "already
                    // falling" (no new crack delay), so an undercut block goes in one piece and crumbles as it lands.
                    if (d >= Iso && Density[below] < Iso && d >= MinEmit && Budget[0] >= d)
                    {
                        Budget[0] -= d;
                        var m = Material[i];
                        Emits.Add(new SoilEmit { Cell = i, Material = m, Units = d, Direction = new float3(0, -1, 0), Fall = 1 });
                        Density[i] = 0;
                        Loose[i] = 0;
                        Changed.Add(i);
                        if ((math.hash(new uint2((uint)i, Tick)) & 3) == 0) Emit(x, y, z, 1, m);
                        var above = i + Stride;
                        if (y + 1 < SizeY - 1 && Density[above] >= Iso && IsGranular(above))
                        {
                            Pending.Remove(above);
                            Pending.TryAdd(above, Time);
                        }

                        WakeAround(i, x, y, z);
                        return;
                    }

                    var amount = math.min(d, 255 - Density[below]);
                    if (amount > 0)
                    {
                        Move(i, below, amount);
                        // Already falling: the receiving cell keeps falling next tick (no new crack delay per voxel).
                        Pending.Remove(below);
                        Pending.TryAdd(below, Time);
                        if (d >= Iso && amount >= 96 && (math.hash(new uint2((uint)i, Tick)) & 7) == 0) Emit(x, y, z, 1, Material[below]);
                        WakeAround(i, x, y, z);
                        WakeAround(below, x, y - 1, z);
                        return;
                    }
                }

                Pending.Remove(i);

                // 2) Angle of repose: only surface cells (nothing on top) slide.
                if (d < Iso)
                {
                    // A soft surface cell never slides, but it is the top of the column under it (VoxelGrid.ColumnLevel):
                    // ground that came into it may have made that column too steep — the cell under it looks again.
                    if (Density[below] >= Iso && IsGranular(below)) Active.Add(below);
                    return;
                }

                if (y + 1 < SizeY && Density[i + Stride] >= Iso) return;   // not the top of its column
                // Grains lying on it hold it where it is, but for a real slump: it is looked at again every tick until they are gone.
                var held = AnyHeld && (Held.Contains(i) || (y + 1 < SizeY && Held.Contains(i + Stride)));
                var tan = Repose(i);
                var threshold = math.max(tan, Cohesion[Material[i]] * ((Loose[i] & GroundFlags.Loose) != 0 ? 0 : 1));
                // Heights by the one measure ground is laid by (VoxelGrid.ColumnLevel): with the soft layer on top.
                var density = Density.AsReadOnlySpan();
                var top = VoxelGrid.ColumnLevel(density, SizeX, SizeY, SizeZ, x, z, y, SlideReach);
                var start = (int)(math.hash(new uint2((uint)i, Tick * 7919u)) & 3);
                for (var k = 0; k < 4; k++)
                {
                    var dir = (start + k) & 3;
                    var nx = x + (dir == 0 ? 1 : dir == 1 ? -1 : 0);
                    var nz = z + (dir == 2 ? 1 : dir == 3 ? -1 : 0);
                    // The field's edge strip is never simulated: ground sliding into it spills out of the field (under the
                    // fence). Treating it as a wall stood every heap at the border up as a sheer cliff.
                    var spill = nx < Margin || nz < Margin || nx >= SizeX - Margin || nz >= SizeZ - Margin;
                    var n = (y * SizeZ + nz) * SizeX + nx;
                    if (Density[n] >= Iso && !IsGranular(n)) continue; // rigid wall beside us

                    // Where the ground goes: the neighbour's top ground cell under our level (a soft layer over it is open
                    // space — it must not hide the real step below), or the cell over it if that one is full.
                    var target = -1;
                    var c = n;
                    for (var s = 0; s <= SlideReach && y - s >= 1; s++, c -= Stride)
                    {
                        if (Density[c] < Iso) continue;
                        target = Density[c] < 255 && IsGranular(c) ? c : c + Stride;
                        break;
                    }

                    if (target < 0) target = n; // deep drop: pour over the edge sideways; it falls from there
                    if (target == i || target < 0 || target >= Density.Length) continue;
                    var height = VoxelGrid.ColumnLevel(density, SizeX, SizeY, SizeZ, nx, nz, y, SlideReach);
                    var diff = top - height;
                    if (diff <= threshold + Slack) continue;
                    var move = (int)math.min(d, math.ceil((diff - tan) * 0.5f * 255f));
                    // Only a real slump (a step of well over a cell and a half) tumbles as grains; slope touch-ups stay cellular
                    // and creep. (At half that, the mound a heap had just gone into was thrown back out as clods — the
                    // ground under it dropped by 15–20 cm in a frame, then took the clods in again.)
                    if (move >= math.max(MinEmit * 2, SlumpUnits) && Budget[0] >= move)
                    {
                        // Hybrid: the top of the cell slides off as grains toward the lower side.
                        Budget[0] -= move;
                        Emits.Add(new SoilEmit
                        {
                            Cell = i, Material = Material[i], Units = move,
                            Direction = new float3(nx - x, 0, nz - z), Fall = 0,
                        });
                        Density[i] = (byte)(d - move);
                        Loose[i] = (byte)(Density[i] == 0 ? 0 : 1);
                        Changed.Add(i);
                        if ((math.hash(new uint2((uint)i, Tick)) & 3) == 0) Emit(x, y, z, 1, Material[i]);
                        WakeAround(i, x, y, z);
                        return;
                    }

                    if (spill)
                    {
                        Spilled[0] += move;
                        Density[i] = (byte)(d - move);
                        Loose[i] = (byte)(Density[i] == 0 ? 0 : 1);
                        Changed.Add(i);
                        WakeAround(i, x, y, z);
                        return;
                    }

                    if (held)
                    {
                        Active.Add(i);
                        return;
                    }

                    // A slope touch-up creeps: a third of what is due each tick, never less than CreepUnits. (Half the excess
                    // at once moved a column by up to 15 cm in one tick — the ground under a heap going into it twitched;
                    // over a few ticks the same slide is smooth. A tower still comes down fast: its share is large.) Only
                    // where grains carry the big moves; the plain cellular soil (no grains) keeps its own pace.
                    if (Hybrid) move = math.min(move, math.max(CreepUnits, move / 3));
                    move = math.min(move, 255 - Density[target]);
                    // A solid box over the column beside, or a cell from it (VoxelGrid.SetSolids): no ground creeps in above
                    // its underside. (It crept in under a conveyor belt from the heap against its side.)
                    if (HasCeiling)
                    {
                        var cap = Ceiling[nz * SizeX + nx];
                        if (!math.isinf(cap)) move = math.min(move, (int)math.floor((cap - height) * 255f));
                    }

                    if (move <= 0) continue;
                    // From the top down, as a slope sheds: the soft layer over the cell first, then the cell. (Taken from
                    // the cell under a soft layer, the two stood both half full — and the drawn ground over such a pair
                    // moves several times as far as the ground that went.)
                    var above = i + Stride;
                    var fromAbove = y + 1 < SizeY - 1 && Density[above] > 0 && IsGranular(above) ? math.min(move, (int)Density[above]) : 0;
                    if (fromAbove > 0) Move(above, target, fromAbove);
                    if (move > fromAbove) Move(i, target, move - fromAbove);
                    if (d >= Iso && move >= 96 && (math.hash(new uint2((uint)i, Tick)) & 3) == 0) Emit(x, y, z, 1, Material[target]);
                    WakeAround(i, x, y, z);
                    WakeAround(target, nx, target / Stride, nz); // what it landed on, under and round it, changed too
                    return;
                }
            }

            private void Move(int from, int to, int amount)
            {
                var receiverWasAir = Density[to] < Iso;
                Density[from] = (byte)(Density[from] - amount);
                Density[to] = (byte)math.min(255, Density[to] + amount);
                if (receiverWasAir) Material[to] = Material[from];
                Loose[to] = 1; // whatever received moving ground is disturbed ground now

                Loose[from] = (byte)(Density[from] == 0 ? 0 : 1); // what's left of disturbed ground is loose too

                // Ground pouring into liquid pushes the liquid up into the space it left.
                if (LiquidAmount[to] > 0)
                {
                    var room = 255 - LiquidAmount[from];
                    if (LiquidType[from] == 0 || LiquidType[from] == LiquidType[to])
                    {
                        var shift = math.min(room, (int)LiquidAmount[to]);
                        LiquidAmount[from] = (byte)(LiquidAmount[from] + shift);
                        if (shift > 0) LiquidType[from] = LiquidType[to];
                        LiquidAmount[to] = (byte)(LiquidAmount[to] - shift);
                        if (LiquidAmount[to] == 0) LiquidType[to] = 0;
                    }
                }

                Changed.Add(from);
                Changed.Add(to);
            }

            /// <summary>
            /// Wakes every cell whose rules read this one: the cell, the layer below (new surface) and above (support
            /// changed), its 4 side neighbours on those levels — and the top of each column beside it up to
            /// <see cref="SlideReach"/> levels higher: a surface cell slides by the height of the column beside it, read
            /// that far down. (Woken one level up only, a cohesive bank beside ground that had sunk slept on over a drop
            /// it could not hold: "nothing is awake" did not mean "everything holds".)
            /// </summary>
            private void WakeAround(int i, int x, int y, int z)
            {
                Active.Add(i);
                for (var dy = -1; dy <= 1; dy++)
                {
                    if (y + dy < 1) continue;
                    if (y + dy >= SizeY - 1) break;
                    var b = i + dy * Stride;
                    if (Density[b] > 0) Active.Add(b);
                    if (x > 0 && Density[b - 1] > 0) Active.Add(b - 1);
                    if (x < SizeX - 1 && Density[b + 1] > 0) Active.Add(b + 1);
                    if (z > 0 && Density[b - SizeX] > 0) Active.Add(b - SizeX);
                    if (z < SizeZ - 1 && Density[b + SizeX] > 0) Active.Add(b + SizeX);
                }

                if (x > 0) WakeTopAbove(i - 1, y);
                if (x < SizeX - 1) WakeTopAbove(i + 1, y);
                if (z > 0) WakeTopAbove(i - SizeX, y);
                if (z < SizeZ - 1) WakeTopAbove(i + SizeX, y);
            }

            /// <summary>The surface cell of a column, if it lies 2 … <see cref="SlideReach"/> levels above <paramref name="y"/>.</summary>
            private void WakeTopAbove(int c, int y)
            {
                for (var s = 2; s <= SlideReach && y + s < SizeY - 1; s++)
                {
                    var b = c + s * Stride;
                    if (Density[b] < Iso) return;                    // the column's top is lower: woken with the three levels
                    if (Density[b + Stride] >= Iso) continue;        // ground on top of it: not the surface yet
                    Active.Add(b);
                    return;
                }
            }

            private void Emit(int x, int y, int z, byte kind, byte material)
            {
                if (Events.Length >= MaxEvents) return;
                Events.Add(new SoilEvent { Position = new float3(x, y, z), Material = material, Kind = kind });
            }
        }
    }
}
