using System;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace Loam
{
    /// <summary>One grain (or handful) of ground in motion. Mass grains carry <see cref="Units"/> of density (255 = a voxel).</summary>
    public struct SoilParticle
    {
        public float3 Position;
        public float3 Previous;
        public float3 Velocity;
        public quaternion Rotation;
        public float3 Spin;
        public float3 From, To; // homing curve
        public float Radius;
        public float Age;
        public float Life;
        public float Rest;      // seconds slow while touching something (→ asleep)
        public float Slept;     // total seconds asleep (→ absorbed); a wake-up doesn't reset it
        public float AbsorbAt;  // seconds asleep before the grain turns back into voxels
        public float Bounce;    // pending restitution along Normal (applied after the substep)
        public float3 Normal;
        public ushort Units;
        public byte Material;
        public byte Kind;
        public byte Flags;
        public byte Wet;        // 0..255 darker / glossier
        public byte Variant;    // shape class: 0 clod, 1 flake, 2 stone (the shape within it comes from Seed)
        public byte Seed;       // fixed at birth: picks the mesh within the class and the texture patch
        /// <summary>How it looks (<see cref="LookIntact"/>, <see cref="LookTurf"/>); 0 = loose spoil.</summary>
        public byte Look;
        public byte Dead;       // 1 = remove, 2 = absorbed (deposit queued)
    }

    /// <summary>Per-instance data for the grain shader (32 bytes).</summary>
    public struct GrainInstance
    {
        public float3 Position;
        public float Scale;
        public uint2 Rotation;  // quaternion as 4 halves
        public uint Packed;     // layer 6 + look 2 | wet 8 | seed 8 | mesh variant 8
        /// <summary>
        /// A grain going into the ground: how far gone (bits 0–7, 255 = flat and one with the ground) and the ground's
        /// normal there (octahedral, 12 + 12 bits). The shader flattens the grain along that normal and takes its picture
        /// over to the ground's. 0 = an ordinary grain.
        /// </summary>
        public uint Melt;

        /// <summary>How far gone into the ground (0..1).</summary>
        public float Melted => (Melt & 255u) / 255f;

        /// <summary>The ground's normal the grain flattens along (meaningful while <see cref="Melted"/> &gt; 0).</summary>
        public float3 Ground
        {
            get
            {
                var f = new float2((Melt >> 8) & 4095u, (Melt >> 20) & 4095u) / 4095f * 2f - 1f;
                var n = new float3(f.x, 1f - math.abs(f.x) - math.abs(f.y), f.y);
                var t = math.saturate(-n.y);
                n.x += n.x >= 0f ? -t : t;
                n.z += n.z >= 0f ? -t : t;
                return math.normalize(n);
            }
        }

        public static uint PackMelt(float melted, float3 ground)
        {
            var n = ground / math.max(1e-6f, math.abs(ground.x) + math.abs(ground.y) + math.abs(ground.z));
            var o = n.y >= 0f ? n.xz : (1f - math.abs(n.zx)) * math.select(new float2(-1f), new float2(1f), n.xz >= 0f);
            var q = (uint2)math.round(math.saturate(o * 0.5f + 0.5f) * 4095f);
            return (uint)math.round(math.saturate(melted) * 255f) | (q.x << 8) | (q.y << 20);
        }

        /// <summary>How thick a grain this far gone is drawn along the ground's normal, and how wide across it, as shares of its size.</summary>
        public static float Thickness(float melted) => 1f - 0.9f * melted;
        public static float Spread(float melted) => 1f + 0.2f * melted;
    }

    /// <summary>Ground handed back to the voxel grid (a grain came to rest).</summary>
    public struct ParticleDeposit
    {
        public int Cell;
        public byte Material;
        public int Units;
    }

    /// <summary>A grain hit the ground hard (dust, sound).</summary>
    public struct ParticleImpact
    {
        public float3 Position;
        public float Speed;
        public byte Material;
    }

    /// <summary>
    /// Hybrid soil: ground at rest is voxels; ground in motion (collapses, blast ejecta, spills, dumped loads) is these
    /// particles. Position-based dynamics (Macklin et al. 2014 "Unified Particle Physics": friction as a positional
    /// constraint), Burst, CPU-side next to the grid so no GPU readback is needed:
    /// <list type="number">
    /// <item>predict (gravity, drag, liquids) with swept collision against the voxel density field (trilinear SDF);</item>
    /// <item>spatial hash (counting sort) → Jacobi contact + static/kinetic friction between grains (piles keep their slope);</item>
    /// <item>voxel / robot capsule projection, velocity from displacement, sleep when slow;</item>
    /// <item>sleeping grains are absorbed back into the grid bottom-up (<see cref="Deposits"/>), mass exactly conserved.</item>
    /// </list>
    /// </summary>
    public sealed class GranularSolver : IDisposable
    {
        public const byte Spray = 0, Mass = 1, Homing = 2;
        /// <summary>
        /// A grain whose ground has gone back into the grid: it carries nothing and touches no other grain — it is only
        /// still drawn. It falls like any clod until it lies on the ground (<see cref="FlagLanded"/>) and only there goes
        /// into the ground it became, over <see cref="SettleSeconds"/>. (Removed on the frame of the hand-over, a heap of
        /// clods snapped into smooth ground; drawn away where it slept, it shrank in the air above the ground.)
        /// </summary>
        public const byte Settle = 3;
        /// <summary>
        /// How long a grain on the ground takes to go: first <see cref="DropSeconds"/> to come down onto the ground as it
        /// is drawn (the mesh is smoothed: it lies centimetres off the density the grains rest on), then the rest to
        /// flatten into it and take its picture.
        /// </summary>
        public const float SettleSeconds = 0.95f;
        public const float DropSeconds = 0.2f;
        /// <summary>The longest a settling grain or a crumb past its time may go on falling before it is drawn away anyway.</summary>
        public const float FallSeconds = 6f;
        /// <summary>A resting grain this near the ground lies on it (and may give its ground back there), m.</summary>
        private const float TouchSkin = 0.03f;
        /// <summary>Free slots kept for new grains: with fewer left, absorbed grains are removed at once.</summary>
        private const int SettleReserve = 512;

        /// <summary>How far gone into the ground a grain is, <paramref name="seconds"/> after it came to lie on it (0..1).</summary>
        public static float Melted(float seconds) => math.smoothstep(DropSeconds, SettleSeconds, seconds);
        public const byte FlagAsleep = 1, FlagContact = 2, FlagHasTo = 4, FlagNoContacts = 8;
        /// <summary>A homing grain heaved up by the blade: it flies and tumbles under gravity (landing on the ground) until
        /// its turn comes, then is sucked in from wherever it lies.</summary>
        public const byte FlagHeave = 16;
        /// <summary>A settling grain or a crumb that has come down: it lies on the ground and is being drawn away there.</summary>
        public const byte FlagLanded = 32;

        /// <summary>Grain looks: a piece of the intact ground (its layer's own photo, like the cut it came from) and, on top
        /// of that, a sod top (a clod cut out of the lawn: grass on its upper face).</summary>
        public const byte LookIntact = 1, LookTurf = 2;
        /// <summary>A piece of a cracked bite: drawn at exactly its cell's size (no per-grain size jitter).</summary>
        public const byte LookFragment = 4;
        private const float ContactSkin = 0.01f; // m: this close to the ground counts as touching it (rest detection)

        /// <summary>Density units carried by a standard grain: ~32 grains per 0.5 m voxel, Ø ≈ 16 cm.</summary>
        public const int UnitsPerGrain = 8;
        public const float MaxRadius = 0.16f;
        private const float Packing = 0.6f;
        private const float GrainFrictionBoost = 1.0f;
        private const int MaxCandidates = 96;
        private const float CellSize = 0.2f;
        private const int TableBits = 15;
        private const int TableSize = 1 << TableBits;

        private readonly VoxelGrid _grid;
        private readonly float _unitVolume;
        private NativeArray<SoilParticle> _particles;
        private NativeArray<float3> _delta, _stab;
        private NativeArray<byte> _wake;
        private NativeArray<int> _cellStart, _cellCount, _sorted;
        private NativeArray<float2> _friction;
        private NativeArray<byte> _rigid;
        private NativeQueue<int> _absorb;
        private NativeQueue<ParticleImpact> _impacts;
        private NativeList<ParticleDeposit> _deposits;
        private NativeList<float4> _left; // grains that gave their ground back this step (position, radius)
        private NativeQueue<ParticleDeposit> _trickle; // ground handed over little by little by grains going into it
        private uint _seed = 1;

        public GranularSolver(VoxelGrid grid, GroundPalette palette, int capacity)
        {
            _grid = grid;
            Capacity = capacity;
            _unitVolume = grid.VoxelSize * grid.VoxelSize * grid.VoxelSize / 255f;
            _particles = new NativeArray<SoilParticle>(capacity, Allocator.Persistent);
            _delta = new NativeArray<float3>(capacity, Allocator.Persistent);
            _stab = new NativeArray<float3>(capacity, Allocator.Persistent);
            _wake = new NativeArray<byte>(capacity, Allocator.Persistent);
            _sorted = new NativeArray<int>(capacity, Allocator.Persistent);
            _cellStart = new NativeArray<int>(TableSize, Allocator.Persistent);
            _cellCount = new NativeArray<int>(TableSize, Allocator.Persistent);
            _absorb = new NativeQueue<int>(Allocator.Persistent);
            _impacts = new NativeQueue<ParticleImpact>(Allocator.Persistent);
            _deposits = new NativeList<ParticleDeposit>(1024, Allocator.Persistent);
            _left = new NativeList<float4>(256, Allocator.Persistent);
            _trickle = new NativeQueue<ParticleDeposit>(Allocator.Persistent);
            Instances = new NativeArray<GrainInstance>(capacity, Allocator.Persistent);
            var n = palette.Hardness.Length;
            _friction = new NativeArray<float2>(n, Allocator.Persistent);
            _rigid = new NativeArray<byte>(n, Allocator.Persistent);
            for (var i = 0; i < n; i++)
            {
                // Grains can't roll here, so the pile's slope ≈ atan(static friction): match the material's angle of repose.
                var tan = palette.Granular[i] ? palette.ReposeTan[i] : GroundPalette.RubbleReposeTan;
                tan = Mathf.Clamp(tan, 0.45f, 1.3f);
                _friction[i] = new float2(tan, tan * 0.8f);
                _rigid[i] = (byte)(palette.Granular[i] ? 0 : 1);
            }
        }

        public int Capacity { get; }
        public int Count { get; private set; }
        public NativeArray<SoilParticle> Particles => _particles;
        /// <summary>Render data written by the last <see cref="Step"/> (first <see cref="Count"/> entries).</summary>
        public NativeArray<GrainInstance> Instances { get; private set; }
        /// <summary>Ground that came to rest this step (apply to the grid, then it is cleared on the next step).</summary>
        public NativeList<ParticleDeposit> Deposits => _deposits;

        public Vector3 Origin { get; set; }
        public int Substeps { get; set; } = 2;
        public int Iterations { get; set; } = 1;
        public float Restitution { get; set; } = 0.15f;
        /// <summary>Seconds a sleeping grain waits (random in range) before it turns back into voxels.</summary>
        public Vector2 AbsorbDelay { get; set; } = new Vector2(0.4f, 1.0f);
        /// <summary>
        /// The share of its going into the ground over which a grain hands its ground to the grid, little by little (so the
        /// surface rises under a heap smoothly). 0 = all at once, the moment it lies on the ground.
        /// </summary>
        public float GiveOver { get; set; } = 0.75f;
        /// <summary>Robot capsule (bottom, top, radius) that pushes grains aside; radius 0 = none.</summary>
        public float3 CapsuleA { get; set; }
        public float3 CapsuleB { get; set; }
        public float CapsuleRadius { get; set; }
        /// <summary>Spray / homing grains that are drawn but carry no mass.</summary>
        public int MassCount { get; private set; }
        /// <summary>Grains lying on the ground and going into it (settling grains and crumbs that have landed).</summary>
        public int LandedCount { get; private set; }
        public long UnitsInFlight { get; private set; }

        /// <summary>Radius of a mass grain carrying <paramref name="units"/> (loose packing).</summary>
        public float RadiusFor(int units) =>
            Mathf.Min(MaxRadius, Mathf.Pow(units * _unitVolume * Packing * 3f / (4f * Mathf.PI), 1f / 3f));

        public int Free => Capacity - Count;

        // ------------------------------------------------------------------ spawning

        /// <summary>Adds a grain; returns its index or -1 when full.</summary>
        public int Add(Vector3 position, Vector3 velocity, int material, byte kind, float radius, float life, int units, byte wet = 0, byte variant = 0,
            byte look = 0)
        {
            if (Count >= Capacity) return -1;
            var h = Next();
            var r = new Unity.Mathematics.Random(h | 1u);
            _particles[Count] = new SoilParticle
            {
                Position = position,
                Previous = position,
                Velocity = velocity,
                Rotation = r.NextQuaternionRotation(),
                Spin = r.NextFloat3Direction() * r.NextFloat(2f, 10f),
                Radius = radius,
                Life = life,
                AbsorbAt = math.lerp(AbsorbDelay.x, AbsorbDelay.y, r.NextFloat()),
                Units = (ushort)Mathf.Clamp(units, 0, ushort.MaxValue),
                Material = (byte)Mathf.Clamp(material, 0, 255),
                Kind = kind,
                Wet = wet,
                Variant = variant,
                Seed = (byte)(h >> 24),
                Look = look,
            };
            return Count++;
        }

        /// <summary>
        /// Real ground as grains filling a box (<paramref name="center"/> ± <paramref name="half"/>): a collapsing voxel, a
        /// spilled scoop. Grains get bigger when the pool is short, never lost: returns the units that did not fit.
        /// </summary>
        public int EmitVolume(Vector3 center, Vector3 half, Vector3 velocity, float jitter, int material, int units, byte wet, byte variantMask,
            int unitsPerGrain = UnitsPerGrain)
        {
            if (units <= 0) return 0;
            var per = Mathf.Clamp(unitsPerGrain, 1, 255);
            var free = Capacity - Count;
            if (free <= 0) return units;
            var needed = (units + per - 1) / per;
            if (needed > free) per = Mathf.Min((units + free - 1) / free, 255);
            var r = new Unity.Mathematics.Random(Next() | 1u);
            // Jittered lattice, never overlapping: overlapping spawns would be pushed apart violently (a heap "explodes").
            var count = (units + per - 1) / per;
            var radius = RadiusFor(per);
            var spacing = radius * 2.05f;
            var size = math.max((float3)(Vector3)half * 2f, spacing);
            var cells = math.max(new int3(1), (int3)math.floor(size / spacing));
            while (cells.x * cells.y * cells.z < count)
            {
                // Not enough room in the box: grow it upward (a falling column), then sideways.
                if (cells.y <= cells.x) cells.y++;
                else { cells.x++; cells.z++; }
            }

            var lattice = cells.x * cells.y * cells.z;
            var stride = math.max(1, lattice / count);
            var origin = new float3(center.x - (cells.x - 1) * spacing * 0.5f, center.y - math.max(half.y - radius, 0f),
                center.z - (cells.z - 1) * spacing * 0.5f);
            var slot = (int)(r.NextUInt() % (uint)stride);
            while (units > 0 && Count < Capacity)
            {
                var u = Mathf.Min(per, units);
                units -= u;
                var k = slot % lattice;
                slot += stride;
                var cell = new int3(k % cells.x, k / (cells.x * cells.z), (k / cells.x) % cells.z);
                var jitter3 = r.NextFloat3(-0.02f, 0.02f) * spacing;
                var p = origin + (float3)cell * spacing + jitter3;
                var v = velocity + (Vector3)(r.NextFloat3Direction() * (jitter * r.NextFloat()));
                var variant = variantMask == 2 ? (byte)2 : (byte)(r.NextFloat() < 0.3f ? 1 : 0);
                Add(p, v, material, Mass, RadiusFor(u) * r.NextFloat(0.88f, 1f), 12f, u, wet, variant);
            }

            return units;
        }

        private uint Next()
        {
            _seed = _seed * 1664525u + 1013904223u;
            return math.hash(new uint2(_seed, (uint)Count));
        }

        /// <summary>Wakes sleeping grains in a world-space box (the ground under them changed).</summary>
        public void WakeBox(Vector3 min, Vector3 max)
        {
            if (Count == 0) return;
            new WakeBoxJob { Particles = _particles, Min = min, Max = max }.Run(Count);
        }

        /// <summary>
        /// Wakes sleeping grains whose own cell or supporting cell (below) is in <paramref name="cells"/> — the voxels under
        /// them changed (soil slid, compacted, a cell was dug). Grains elsewhere sleep on.
        /// </summary>
        public void WakeCells(NativeList<int> cells)
        {
            if (Count == 0 || cells.Length == 0) return;
            var set = new NativeParallelHashSet<int>(cells.Length * 2, Allocator.TempJob);
            for (var k = 0; k < cells.Length; k++) set.Add(cells[k]);
            new WakeCellsJob
            {
                Particles = _particles, Cells = set, Origin = Origin, VoxelSize = _grid.VoxelSize,
                SizeX = _grid.SizeX, SizeY = _grid.SizeY, SizeZ = _grid.SizeZ,
            }.Schedule(Count, 256).Complete();
            set.Dispose();
        }

        /// <summary>Lands every mass grain now (before a save, or to make room). Deposits go to <see cref="Deposits"/>.</summary>
        public void AbsorbAll()
        {
            _deposits.Clear();
            for (var i = 0; i < Count; i++)
            {
                var p = _particles[i];
                if ((p.Kind == Mass || p.Kind == Settle) && p.Units > 0)
                    _deposits.Add(new ParticleDeposit { Cell = DropCell(p.Position), Material = p.Material, Units = p.Units });
            }

            Count = 0;
            MassCount = 0;
            UnitsInFlight = 0;
        }

        /// <summary>Absorbs every resting grain inside a world sphere into <see cref="Deposits"/> (the scoop takes them too).</summary>
        public void AbsorbWithin(Vector3 center, float radius)
        {
            var r2 = radius * radius;
            for (var i = 0; i < Count; i++)
            {
                var p = _particles[i];
                if ((p.Kind != Mass && p.Kind != Settle) || p.Dead != 0 || math.distancesq(p.Position, center) > r2) continue;
                if (p.Units > 0) _deposits.Add(new ParticleDeposit { Cell = DropCell(p.Position), Material = p.Material, Units = p.Units });
                p.Dead = 2;
                _particles[i] = p;
            }

            Compact();
        }

        /// <summary>The cell a grain falls into: straight down to the first ground below it.</summary>
        private int DropCell(float3 p)
        {
            var g = _grid;
            var c = (int3)math.round((p - (float3)Origin) / g.VoxelSize);
            c.x = math.clamp(c.x, 0, g.SizeX - 1);
            c.z = math.clamp(c.z, 0, g.SizeZ - 1);
            c.y = math.clamp(c.y, 1, g.SizeY - 2);
            while (c.y > 1 && g.Density[g.Index(c.x, c.y - 1, c.z)] < VoxelGrid.Iso) c.y--;
            return g.Index(c.x, c.y, c.z);
        }

        // ------------------------------------------------------------------ stepping

        public NativeQueue<ParticleImpact> Impacts => _impacts;

        /// <summary>Advances <paramref name="dt"/> seconds. Fills <see cref="Deposits"/>, <see cref="Impacts"/>, <see cref="Instances"/>.</summary>
        public void Step(float dt, float3 homingTarget, bool hasHomingTarget)
        {
            _deposits.Clear();
            if (Count == 0)
            {
                MassCount = 0;
                UnitsInFlight = 0;
                return;
            }

            var substeps = math.max(1, Substeps);
            var h = dt / substeps;
            var field = Field();
            var capsule = new Capsule { A = CapsuleA, B = CapsuleB, Radius = CapsuleRadius };

            for (var s = 0; s < substeps; s++)
            {
                var last = s == substeps - 1;
                var handle = new PredictJob
                {
                    Particles = _particles, Field = field, Friction = _friction, Dt = h, Restitution = Restitution,
                    HomingTarget = homingTarget, HasHomingTarget = hasHomingTarget, Impacts = _impacts.AsParallelWriter(),
                    Trickle = _trickle.AsParallelWriter(), Last = last, GiveOver = GiveOver,
                }.Schedule(Count, 128);
                handle = new HashJob
                {
                    Particles = _particles, Count = Count, CellStart = _cellStart, CellCount = _cellCount, Sorted = _sorted,
                }.Schedule(handle);
                for (var it = 0; it < math.max(1, Iterations); it++)
                {
                    handle = new ContactJob
                    {
                        Particles = _particles, Delta = _delta, Stab = _stab, Wake = _wake, CellStart = _cellStart, CellCount = _cellCount,
                        Sorted = _sorted, Friction = _friction, Dt = h,
                    }.Schedule(Count, 64, handle);
                    handle = new ApplyJob { Particles = _particles, Delta = _delta, Stab = _stab }.Schedule(Count, 256, handle);
                }

                handle = new FinishJob
                {
                    Particles = _particles, Wake = _wake, Field = field, Friction = _friction, Capsule = capsule, Dt = h,
                    Absorb = _absorb.AsParallelWriter(), Last = last,
                }.Schedule(Count, 128, handle);
                handle.Complete();
            }

            // Ground handed over this step by the grains going into the ground (a little each, see PredictJob).
            while (_trickle.TryDequeue(out var given)) _deposits.Add(given);

            // Grains that slept long enough go back into the grid (bottom-up: lowest first, so the pile's surface stays grains).
            // The ground goes to the surface under the grain (never into a cell hanging in the air).
            _left.Clear();
            while (_absorb.TryDequeue(out var i))
            {
                var p = _particles[i];
                if (p.Dead != 0 || p.Kind != Mass) continue;
                _left.Add(new float4(p.Position, p.Radius));
                if (Count < _particles.Length - SettleReserve)
                {
                    // From here on it takes no part in the pile: it goes into the ground. It still holds its ground and
                    // hands it over little by little while it goes flat (so the surface rises smoothly under it, not in
                    // one jump as a whole layer of the heap hands over at once) — once it lies on the ground: until
                    // then it falls (it may have been resting on grains that are gone, or in flight).
                    p.Kind = Settle;
                    p.Slept = p.Units; // what it had to give (Units counts down)
                    p.Age = 0f;
                    p.Life = FallSeconds;
                    p.Velocity = float3.zero;
                    p.Rest = 0f;
                    p.Flags = 0;
                }
                else
                {
                    // The pool is nearly full: new ground in flight matters more than the farewell.
                    _deposits.Add(new ParticleDeposit { Cell = DropCell(p.Position), Material = p.Material, Units = p.Units });
                    p.Dead = 2;
                }

                _particles[i] = p;
            }

            // What lay on a grain that is gone has nothing under it any more: it wakes and comes down.
            if (_left.Length > 0)
                new WakeOnJob { Particles = _particles, Left = _left, CellStart = _cellStart, CellCount = _cellCount, Sorted = _sorted }.Run();

            Compact();
            var stats = new NativeArray<long>(3, Allocator.TempJob);
            new InstanceJob { Particles = _particles, Instances = Instances, Count = Count, Stats = stats }.Run();
            MassCount = (int)stats[0];
            UnitsInFlight = stats[1];
            LandedCount = (int)stats[2];
            stats.Dispose();
        }

        private DensityField Field()
        {
            var g = _grid;
            return new DensityField
            {
                Density = g.NativeDensity,
                Liquid = g.NativeLiquidAmount,
                SizeX = g.SizeX, SizeY = g.SizeY, SizeZ = g.SizeZ,
                VoxelSize = g.VoxelSize,
                Origin = Origin,
            };
        }

        // ------------------------------------------------------------------ measuring (tests, dev tools)

        /// <summary>Grains on their way out (see <see cref="IsLeaving"/>) and how far above the ground they are.</summary>
        public struct LeavingStats
        {
            /// <summary>Grains that are being drawn away now.</summary>
            public int Count;
            /// <summary>Of those, how many have air under them (more than <see cref="AirGap"/>).</summary>
            public int InAir;
            /// <summary>The largest and the mean gap between such a grain's lowest drawn point and the ground (m).</summary>
            public float MaxGap, MeanGap;
        }

        /// <summary>A gap under a grain (m) from which it counts as being in the air.</summary>
        public const float AirGap = 0.03f;
        /// <summary>Half the height of the unit grain mesh: a grain drawn at scale s reaches s · this below its centre.</summary>
        private const float MeshRadius = 0.45f;

        /// <summary>
        /// How far above the ground a point is (m): straight down to the surface the grains collide with (the one that is
        /// drawn). 0 = in the ground; <paramref name="max"/> = nothing that near.
        /// </summary>
        public float HeightAboveGround(Vector3 world, float max = 8f)
        {
            var field = Field();
            var v = field.ToVoxel(world);
            if (field.Sample(v) >= VoxelGrid.Iso) return 0f;
            const float coarse = 0.1f;
            var prev = 0f;
            for (var h = coarse; h <= max + coarse; h += coarse)
            {
                if (field.Sample(v - new float3(0, h / field.VoxelSize, 0)) < VoxelGrid.Iso)
                {
                    prev = h;
                    continue;
                }

                float lo = prev, hi = h; // the surface lies between: halve down to a millimetre
                for (var k = 0; k < 8; k++)
                {
                    var mid = (lo + hi) * 0.5f;
                    if (field.Sample(v - new float3(0, mid / field.VoxelSize, 0)) < VoxelGrid.Iso) lo = mid;
                    else hi = mid;
                }

                return math.min(hi, max);
            }

            return max;
        }

        /// <summary>Whether a point is inside the ground (the density the grains collide with).</summary>
        public bool InGround(Vector3 world)
        {
            var field = Field();
            return field.Sample(field.ToVoxel(world)) >= VoxelGrid.Iso;
        }

        /// <summary>Grain <paramref name="i"/> is on its way out: being drawn away rather than lying or flying as ground.</summary>
        public bool IsLeaving(int i)
        {
            var p = _particles[i];
            if (p.Dead != 0) return false;
            if ((p.Kind != Settle && p.Kind != Spray) || (p.Flags & FlagLanded) == 0) return false;
            if (Field().InLiquid(p.Position)) return false; // under water a clod falls apart where it is: not "in the air"
            return SinceLanded(p) > DropSeconds; // past coming down: it is being flattened into the ground
        }

        /// <summary>
        /// How far a point is from the nearest ground in any direction (m; 0 = in it) — a grain leaning on a bank lies on
        /// the ground though there is air straight under it. Searched out to <paramref name="max"/>; beyond that, the
        /// height straight above the ground.
        /// </summary>
        public float DistanceToGround(Vector3 world, float max = 0.4f)
        {
            var field = Field();
            var v = field.ToVoxel(world);
            if (field.Sample(v) >= VoxelGrid.Iso) return 0f;
            const float step = 0.02f;
            for (var r = step; r <= max; r += step)
            {
                for (var k = 0; k < Directions.Length; k++)
                {
                    var d = Directions[k];
                    if (field.Sample(v + d * (r / field.VoxelSize)) < VoxelGrid.Iso) continue;
                    float lo = r - step, hi = r; // between the last sphere and this one: halve down to a millimetre
                    for (var b = 0; b < 5; b++)
                    {
                        var mid = (lo + hi) * 0.5f;
                        if (field.Sample(v + d * (mid / field.VoxelSize)) < VoxelGrid.Iso) lo = mid;
                        else hi = mid;
                    }

                    return hi;
                }
            }

            return math.max(max, HeightAboveGround(world));
        }

        private static readonly float3[] Directions = BuildDirections();

        private static float3[] BuildDirections()
        {
            // Straight down first (the usual answer), then an even sphere of directions (golden-angle spiral).
            const int n = 120;
            var list = new float3[n + 1];
            list[0] = new float3(0, -1, 0);
            for (var k = 0; k < n; k++)
            {
                var y = 1f - 2f * (k + 0.5f) / n;
                var ring = math.sqrt(math.max(0f, 1f - y * y));
                var a = k * 2.399963f;
                list[k + 1] = new float3(math.cos(a) * ring, -y, math.sin(a) * ring); // from below upwards
            }

            return list;
        }

        /// <summary>The gap between grain <paramref name="i"/> as it is drawn and the nearest ground (m; 0 = it touches or is in it).</summary>
        public float GapUnder(int i)
        {
            var inst = Instances[i];
            return math.max(0f, DistanceToGround((Vector3)inst.Position) - DrawnReach(inst));
        }

        /// <summary>How far below its centre a grain is drawn (m): its radius, less as it flattens.</summary>
        public static float DrawnReach(GrainInstance inst) => inst.Scale * MeshRadius * GrainInstance.Thickness(inst.Melted);

        /// <summary>Seconds since a settling grain or a crumb came to lie on the ground.</summary>
        private static float SinceLanded(SoilParticle p) => p.Kind == Settle ? p.Age : SettleSeconds - (p.Life - p.Age);

        /// <summary>Measures the grains that are on their way out, as drawn by the last <see cref="Step"/>.</summary>
        public LeavingStats Leaving()
        {
            var s = new LeavingStats();
            var sum = 0f;
            for (var i = 0; i < Count; i++)
            {
                if (!IsLeaving(i) || Instances[i].Scale <= 1e-4f) continue;
                var gap = GapUnder(i);
                s.Count++;
                sum += gap;
                if (gap > AirGap) s.InAir++;
                if (gap > s.MaxGap) s.MaxGap = gap;
            }

            s.MeanGap = s.Count > 0 ? sum / s.Count : 0f;
            return s;
        }

        /// <summary>Swap-removes dead grains (keeps the arrays dense).</summary>
        private void Compact()
        {
            var n = Count;
            for (var i = n - 1; i >= 0; i--)
            {
                if (_particles[i].Dead == 0) continue;
                n--;
                _particles[i] = _particles[n];
            }

            Count = n;
        }

        public void Dispose()
        {
            if (_particles.IsCreated) _particles.Dispose();
            if (_delta.IsCreated) _delta.Dispose();
            if (_stab.IsCreated) _stab.Dispose();
            if (_wake.IsCreated) _wake.Dispose();
            if (_sorted.IsCreated) _sorted.Dispose();
            if (_cellStart.IsCreated) _cellStart.Dispose();
            if (_cellCount.IsCreated) _cellCount.Dispose();
            if (_friction.IsCreated) _friction.Dispose();
            if (_rigid.IsCreated) _rigid.Dispose();
            if (_absorb.IsCreated) _absorb.Dispose();
            if (_impacts.IsCreated) _impacts.Dispose();
            if (_deposits.IsCreated) _deposits.Dispose();
            if (_left.IsCreated) _left.Dispose();
            if (_trickle.IsCreated) _trickle.Dispose();
            if (Instances.IsCreated) Instances.Dispose();
        }

        // ------------------------------------------------------------------ voxel field

        /// <summary>The voxel density as a signed distance (trilinear, the same values Surface Nets meshes).</summary>
        private struct DensityField
        {
            [ReadOnly] public NativeArray<byte> Density;
            [ReadOnly] public NativeArray<byte> Liquid;
            public int SizeX, SizeY, SizeZ;
            public float VoxelSize;
            public float3 Origin;

            private float At(int x, int y, int z)
            {
                if (y < 0) return 255f;
                if (y >= SizeY) return 0f;
                x = math.clamp(x, 0, SizeX - 1);
                z = math.clamp(z, 0, SizeZ - 1);
                return Density[(y * SizeZ + z) * SizeX + x];
            }

            /// <summary>Trilinear density at a point in voxel units.</summary>
            public float Sample(float3 v)
            {
                var f = math.floor(v);
                var t = v - f;
                var c = (int3)f;
                var c000 = At(c.x, c.y, c.z); var c100 = At(c.x + 1, c.y, c.z);
                var c010 = At(c.x, c.y + 1, c.z); var c110 = At(c.x + 1, c.y + 1, c.z);
                var c001 = At(c.x, c.y, c.z + 1); var c101 = At(c.x + 1, c.y, c.z + 1);
                var c011 = At(c.x, c.y + 1, c.z + 1); var c111 = At(c.x + 1, c.y + 1, c.z + 1);
                var x00 = math.lerp(c000, c100, t.x); var x10 = math.lerp(c010, c110, t.x);
                var x01 = math.lerp(c001, c101, t.x); var x11 = math.lerp(c011, c111, t.x);
                return math.lerp(math.lerp(x00, x10, t.y), math.lerp(x01, x11, t.y), t.z);
            }

            public float3 ToVoxel(float3 world) => (world - Origin) / VoxelSize;

            /// <summary>
            /// Pushes a sphere out of the ground. Returns penetration (m, 0 = free) and the outward normal. Distance from
            /// density: (Iso − ρ) / |∇ρ| — exact for the generator's linear ramps, close for carved and deposited ground.
            /// </summary>
            public float Penetration(float3 world, float radius, out float3 normal)
            {
                normal = new float3(0, 1, 0);
                var v = ToVoxel(world);
                var d = Sample(v);
                if (d < 12f) return 0f; // far from any ground (gradients stay ≤ 255 per voxel; grains are < 0.35 voxel)
                const float e = 0.5f;
                var grad = new float3(
                    Sample(v + new float3(e, 0, 0)) - Sample(v - new float3(e, 0, 0)),
                    Sample(v + new float3(0, e, 0)) - Sample(v - new float3(0, e, 0)),
                    Sample(v + new float3(0, 0, e)) - Sample(v - new float3(0, 0, e))) / (2f * e);
                var len = math.length(grad);
                if (len < 1f)
                {
                    // Deep inside (flat density): push straight up.
                    return d >= VoxelGrid.Iso ? radius + VoxelSize * 0.25f : 0f;
                }

                normal = -grad / len;
                var dist = (VoxelGrid.Iso - d) / math.max(len, 24f) * VoxelSize; // + outside, − inside (m)
                var pen = radius - dist;
                return pen > 0f ? pen : 0f;
            }

            /// <summary>
            /// Whether a sphere really reaches the ground: the density itself is read at its centre and round its lower
            /// half and sides — no extrapolation, unlike <see cref="Penetration"/>, which takes a faint bump of density
            /// (a part-filled cell that draws no surface) for ground a few centimetres away. Out: the ground's outward
            /// normal where it is reached.
            /// </summary>
            public bool Touches(float3 world, float radius, out float3 normal)
            {
                normal = new float3(0, 1, 0);
                var v = ToVoxel(world);
                var r = radius / VoxelSize;
                var at = v;
                var found = Sample(v) >= VoxelGrid.Iso;
                for (var iy = -1; iy <= 0 && !found; iy++)
                for (var iz = -1; iz <= 1 && !found; iz++)
                for (var ix = -1; ix <= 1 && !found; ix++)
                {
                    if (ix == 0 && iy == 0 && iz == 0) continue;
                    var q = v + math.normalize(new float3(ix, iy, iz)) * r;
                    if (Sample(q) < VoxelGrid.Iso) continue;
                    at = q;
                    found = true;
                }

                if (!found) return false;
                const float e = 0.5f;
                var grad = new float3(
                    Sample(at + new float3(e, 0, 0)) - Sample(at - new float3(e, 0, 0)),
                    Sample(at + new float3(0, e, 0)) - Sample(at - new float3(0, e, 0)),
                    Sample(at + new float3(0, 0, e)) - Sample(at - new float3(0, 0, e)));
                var len = math.length(grad);
                if (len > 1f) normal = -grad / len;
                return true;
            }

            /// <summary>The cell a grain's ground goes into: straight down to the first ground under it (never a cell in the air).</summary>
            public int DropCell(float3 world)
            {
                var c = (int3)math.round(ToVoxel(world));
                c.x = math.clamp(c.x, 0, SizeX - 1);
                c.z = math.clamp(c.z, 0, SizeZ - 1);
                c.y = math.clamp(c.y, 1, SizeY - 2);
                while (c.y > 1 && Density[((c.y - 1) * SizeZ + c.z) * SizeX + c.x] < VoxelGrid.Iso) c.y--;
                return (c.y * SizeZ + c.z) * SizeX + c.x;
            }

            public bool InLiquid(float3 world)
            {
                var c = (int3)math.round(ToVoxel(world));
                if (c.y < 0 || c.y >= SizeY) return false;
                c.x = math.clamp(c.x, 0, SizeX - 1);
                c.z = math.clamp(c.z, 0, SizeZ - 1);
                return Liquid[(c.y * SizeZ + c.z) * SizeX + c.x] > 64;
            }

            public bool Supported(float3 world)
            {
                var c = (int3)math.round(ToVoxel(world));
                if (c.y <= 1) return true;
                c.x = math.clamp(c.x, 0, SizeX - 1);
                c.z = math.clamp(c.z, 0, SizeZ - 1);
                c.y = math.min(c.y, SizeY - 1);
                var i = (c.y * SizeZ + c.z) * SizeX + c.x;
                return Density[i] >= VoxelGrid.Iso || Density[i - SizeX * SizeZ] >= VoxelGrid.Iso;
            }
        }

        private struct Capsule
        {
            public float3 A, B;
            public float Radius;

            public float Penetration(float3 p, float r, out float3 n)
            {
                n = default;
                if (Radius <= 0f) return 0f;
                var ab = B - A;
                var t = math.saturate(math.dot(p - A, ab) / math.max(math.dot(ab, ab), 1e-6f));
                var d = p - (A + ab * t);
                var len = math.length(d);
                var pen = Radius + r - len;
                if (pen <= 0f) return 0f;
                n = len > 1e-5f ? d / len : new float3(1, 0, 0);
                return pen;
            }
        }

        /// <summary>Pushes a grain out of the ground along <paramref name="n"/> with Coulomb friction on its substep motion.</summary>
        private static void Project(ref SoilParticle p, float pen, float3 n, float2 mu)
        {
            // Only the part of the overlap the grain moved into this substep becomes (inelastic) velocity; overlap from the
            // ground growing under it (absorbed grains raise the surface) or from being born inside is resolved silently.
            var movedIn = math.max(0f, -math.dot(p.Position - p.Previous, n));
            p.Position += n * pen;
            var extra = pen - movedIn;
            if (extra > 0f) p.Previous += n * extra;
            p.Flags |= FlagContact;
            var disp = p.Position - p.Previous;
            var tangent = disp - math.dot(disp, n) * n;
            var tl = math.length(tangent);
            if (tl <= 1e-7f) return;
            if (tl < mu.x * pen) p.Position -= tangent;
            else p.Position -= tangent * math.min(mu.y * pen / tl, 1f);
        }

        private static int Hash(int3 c) => (int)(math.hash(c) & (TableSize - 1));
        private static int3 CellOf(float3 p) => (int3)math.floor(p / CellSize);

        // ------------------------------------------------------------------ jobs

        /// <summary>
        /// Wakes the sleeping grains that lay on a grain that has just gone — and, in turn, the ones that lay on those: the
        /// whole stack over it comes down, not just its next layer. Uses the spatial hash of the step's last substep.
        /// </summary>
        [BurstCompile]
        private struct WakeOnJob : IJob
        {
            public NativeArray<SoilParticle> Particles;
            /// <summary>Grains that went (position, radius); grains woken here are appended, so their riders wake too.</summary>
            public NativeList<float4> Left;
            [ReadOnly] public NativeArray<int> CellStart, CellCount, Sorted;

            public void Execute()
            {
                for (var k = 0; k < Left.Length; k++)
                {
                    var l = Left[k];
                    var range = (int)math.ceil((l.w + MaxRadius + 0.02f) / CellSize);
                    var c0 = CellOf(l.xyz);
                    for (var dz = -range; dz <= range; dz++)
                    for (var dy = -1; dy <= range; dy++) // what lies on it is not under it
                    for (var dx = -range; dx <= range; dx++)
                    {
                        var h = Hash(c0 + new int3(dx, dy, dz));
                        var start = CellStart[h];
                        var n = CellCount[h];
                        for (var q = 0; q < n; q++)
                        {
                            var j = Sorted[start + q];
                            var p = Particles[j];
                            if (p.Kind != Mass || p.Dead != 0 || (p.Flags & FlagAsleep) == 0) continue;
                            var d = p.Position - l.xyz;
                            var reach = p.Radius + l.w + 0.02f;
                            var d2 = math.lengthsq(d);
                            // Lying on it: touching, with its centre clearly above (a neighbour beside it stands on its own).
                            if (d2 > reach * reach || d.y < 0.35f * math.sqrt(d2)) continue;
                            p.Flags &= unchecked((byte)~FlagAsleep);
                            p.Rest = 0f;
                            Particles[j] = p;
                            Left.Add(new float4(p.Position, p.Radius));
                        }
                    }
                }
            }
        }

        [BurstCompile]
        private struct WakeBoxJob : IJobFor
        {
            public NativeArray<SoilParticle> Particles;
            public float3 Min, Max;

            public void Execute(int i)
            {
                var p = Particles[i];
                if ((p.Flags & FlagAsleep) == 0) return;
                var r = p.Radius + 0.3f;
                if (math.any(p.Position < Min - r) || math.any(p.Position > Max + r)) return;
                p.Flags &= unchecked((byte)~FlagAsleep);
                p.Rest = 0f;
                Particles[i] = p;
            }
        }

        [BurstCompile]
        private struct WakeCellsJob : IJobParallelFor
        {
            public NativeArray<SoilParticle> Particles;
            [ReadOnly] public NativeParallelHashSet<int> Cells;
            public float3 Origin;
            public float VoxelSize;
            public int SizeX, SizeY, SizeZ;

            public void Execute(int i)
            {
                var p = Particles[i];
                if ((p.Flags & FlagAsleep) == 0) return;
                var c = (int3)math.round((p.Position - Origin) / VoxelSize);
                if (c.x < 0 || c.z < 0 || c.x >= SizeX || c.z >= SizeZ || c.y < 1 || c.y >= SizeY) return;
                var idx = (c.y * SizeZ + c.z) * SizeX + c.x;
                if (!Cells.Contains(idx) && !Cells.Contains(idx - SizeX * SizeZ)) return;
                p.Flags &= unchecked((byte)~FlagAsleep);
                p.Rest = 0f;
                Particles[i] = p;
            }
        }

        [BurstCompile]
        private struct PredictJob : IJobParallelFor
        {
            public NativeArray<SoilParticle> Particles;
            public DensityField Field;
            [ReadOnly] public NativeArray<float2> Friction;
            public float Dt, Restitution;
            public float3 HomingTarget;
            public bool HasHomingTarget;
            public NativeQueue<ParticleImpact>.ParallelWriter Impacts;
            public NativeQueue<ParticleDeposit>.ParallelWriter Trickle;
            public bool Last;
            public float GiveOver;

            /// <summary>A settling grain hands over what is due of its ground by now (<paramref name="share"/> of it, 1 = all).</summary>
            private void Give(ref SoilParticle p, float share)
            {
                if (p.Units == 0) return;
                var all = (int)(p.Slept + 0.5f);
                var due = share >= 1f ? all : (int)(all * math.saturate(share));
                var give = math.min((int)p.Units, due - (all - p.Units));
                if (give <= 0) return;
                Trickle.Enqueue(new ParticleDeposit { Cell = Field.DropCell(p.Position), Material = p.Material, Units = give });
                p.Units = (ushort)(p.Units - give);
            }

            public void Execute(int i)
            {
                var p = Particles[i];
                if (p.Dead != 0) return;
                p.Age += Dt;
                if (p.Kind == Settle)
                {
                    if ((p.Flags & FlagLanded) != 0)
                    {
                        if (p.Age >= p.Life)
                        {
                            Give(ref p, 1f);
                            p.Dead = 1; // gone into the ground
                            Particles[i] = p;
                            return;
                        }

                        if (Field.Touches(p.Position, p.Radius + 0.1f, out var under))
                        {
                            // Its ground goes into the grid as it goes flat: all of it by the time it is three quarters gone.
                            if (Last) Give(ref p, GiveOver > 0f ? p.Age / (p.Life * GiveOver) : 1f);
                            if ((p.Flags & FlagHasTo) == 0) p.Normal = under;
                            Particles[i] = p;
                            return;
                        }

                        // The ground it lay on has gone from under it (a bank slid, a crater wall came down): it is a clod
                        // again, falls, and goes into the ground where it lands — never in the air where the ground was.
                        p.Flags &= unchecked((byte)~(FlagLanded | FlagHasTo));
                        p.Age = 0f;
                        p.Life = FallSeconds;
                        p.Velocity = float3.zero;
                    }

                    // Not on the ground yet (it rested on grains that are gone, on a part-filled cell that draws no
                    // surface, or was in flight): it falls, straight down, to where the ground really is — read from the
                    // density itself. In the ground already (the ground it became rose round it)? Then it is there.
                    var wet = Field.InLiquid(p.Position);
                    p.Velocity = new float3(0, p.Velocity.y + (wet ? -2.5f : -9.81f) * Dt, 0);
                    p.Velocity *= 1f - (wet ? 6f : 0.15f) * Dt;
                    var fall = p.Velocity * Dt;
                    var n = math.clamp((int)math.ceil(math.length(fall) / (Field.VoxelSize * 0.2f)), 1, 16);
                    var landed = Field.Touches(p.Position, p.Radius + ContactSkin, out var ground);
                    for (var k = 0; k < n && !landed; k++)
                    {
                        var from = p.Position;
                        p.Position += fall / n;
                        if (!Field.Touches(p.Position, p.Radius + ContactSkin, out ground)) continue;
                        landed = true;
                        var to = p.Position; // back up to where it first touches (within millimetres)
                        for (var b = 0; b < 5; b++)
                        {
                            var mid = (from + to) * 0.5f;
                            if (Field.Touches(mid, p.Radius + ContactSkin, out var g2))
                            {
                                to = mid;
                                ground = g2;
                            }
                            else from = mid;
                        }

                        p.Position = to;
                    }

                    if (landed)
                    {
                        p.Flags |= FlagLanded;
                        p.Normal = ground;
                        p.Age = 0f;
                        p.Life = SettleSeconds;
                        p.Velocity = float3.zero;
                    }
                    else if (p.Age >= p.Life)
                    {
                        Give(ref p, 1f); // (its ground still goes back, to the nearest column)
                        p.Dead = 1; // it has fallen for FallSeconds and met no ground: out of the world
                    }
                    else
                    {
                        var turn = p.Spin * Dt;
                        if (math.lengthsq(turn) > 1e-10f) p.Rotation = math.normalize(math.mul(p.Rotation, quaternion.Euler(turn)));
                    }

                    Particles[i] = p;
                    return;
                }

                p.Previous = p.Position;
                p.Flags &= unchecked((byte)~FlagContact);

                if (p.Kind == Homing)
                {
                    // Age < 0: still waiting its turn where it broke off (a bite crumbles, then streams in grain by grain).
                    // A heaved piece spends that time flying: it falls through to the physical step below.
                    var heaved = (p.Flags & FlagHeave) != 0;
                    if (p.Age < 0f && !heaved)
                    {
                        Particles[i] = p;
                        return;
                    }

                    if (p.Age < 0f)
                    {
                        p.Rotation = math.normalize(math.mul(p.Rotation, quaternion.Euler(p.Spin * Dt)));
                        goto Physical;
                    }

                    if (heaved)
                    {
                        p.Flags &= unchecked((byte)~FlagHeave);
                        p.From = p.Position; // sucked in from where it came down
                    }

                    var t = math.saturate(p.Age / p.Life);
                    var end = (p.Flags & FlagHasTo) != 0 ? p.To : HasHomingTarget ? HomingTarget : p.From + new float3(0, 1, 0);
                    var span = end - p.From;
                    var reach = math.length(span);
                    // Suction: slow to tear loose, then accelerating into the intake along a low arc, swirling around
                    // the stream axis like air pulling it in.
                    var k = t * t * (1.6f - 0.6f * t);
                    var mid = (p.From + end) * 0.5f + new float3(0, math.min(0.9f, 0.3f * reach), 0);
                    var pos = math.lerp(math.lerp(p.From, mid, k), math.lerp(mid, end, k), k);
                    if (reach > 1e-3f)
                    {
                        var dir = span / reach;
                        var side = math.normalizesafe(math.cross(dir, new float3(0, 1, 0)), new float3(1, 0, 0));
                        var up = math.cross(side, dir);
                        var a = p.Spin.x * 3.1f + t * 9f;
                        pos += (side * math.cos(a) + up * math.sin(a)) * (0.16f * math.sin(math.PI * t) * (1f - t));
                    }

                    p.Position = pos;
                    p.Radius *= 1f - Dt * 1.5f * (0.4f + t);
                    var spin = p.Spin * Dt * (1f + 2f * t);
                    p.Rotation = math.normalize(math.mul(p.Rotation, quaternion.Euler(spin)));
                    if (t >= 1f) p.Dead = 1;
                    Particles[i] = p;
                    return;
                }

                if ((p.Flags & FlagAsleep) != 0)
                {
                    Particles[i] = p;
                    return;
                }

                Physical:
                var liquid = Field.InLiquid(p.Position);
                p.Velocity += new float3(0, liquid ? -2.5f : -9.81f, 0) * Dt;
                p.Velocity *= 1f - (liquid ? 6f : 0.15f) * Dt;

                // Swept move: never more than ~0.4 voxel between collision tests (blast ejecta at 30 m/s can't tunnel).
                var move = p.Velocity * Dt;
                var dist = math.length(move);
                var steps = math.clamp((int)math.ceil(dist / (Field.VoxelSize * 0.4f)), 1, 16);
                var stepMove = move / steps;
                for (var k = 0; k < steps; k++)
                {
                    p.Position += stepMove;
                    var pen = Field.Penetration(p.Position, p.Radius, out var n);
                    if (pen <= 0f) continue;
                    Project(ref p, pen, n, Friction[math.min(p.Material, Friction.Length - 1)]);
                    var vn = math.dot(p.Velocity, n);
                    if (vn < 0f)
                    {
                        // A hard landing bounces a little and kicks up dust; slow contacts are perfectly inelastic.
                        if (vn < -2.5f)
                        {
                            p.Bounce = -vn * Restitution;
                            p.Normal = n;
                            if (p.Kind == Mass && vn < -4f) Impacts.Enqueue(new ParticleImpact { Position = p.Position, Speed = -vn, Material = p.Material });
                        }

                        p.Spin *= 0.6f;
                    }

                    break;
                }

                Particles[i] = p;
            }
        }

        /// <summary>Counting sort of mass grains into the spatial hash (single job: ~0.1 ms for 32k).</summary>
        [BurstCompile]
        private struct HashJob : IJob
        {
            [ReadOnly] public NativeArray<SoilParticle> Particles;
            public int Count;
            public NativeArray<int> CellStart, CellCount, Sorted;

            public void Execute()
            {
                for (var c = 0; c < TableSize; c++) CellCount[c] = 0;

                for (var i = 0; i < Count; i++)
                {
                    var p = Particles[i];
                    if (p.Kind != Mass || p.Dead != 0) continue;
                    CellCount[Hash(CellOf(p.Position))]++;
                }

                var sum = 0;
                for (var c = 0; c < TableSize; c++)
                {
                    CellStart[c] = sum;
                    sum += CellCount[c];
                    CellCount[c] = 0;
                }

                for (var i = 0; i < Count; i++)
                {
                    var p = Particles[i];
                    if (p.Kind != Mass || p.Dead != 0) continue;
                    var h = Hash(CellOf(p.Position));
                    Sorted[CellStart[h] + CellCount[h]++] = i;
                }
            }
        }

        /// <summary>Jacobi pass: each awake grain sums its corrections from overlapping neighbours (+ friction).</summary>
        [BurstCompile]
        private struct ContactJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<SoilParticle> Particles;
            [WriteOnly] public NativeArray<float3> Delta, Stab;
            [NativeDisableParallelForRestriction] public NativeArray<byte> Wake;
            [ReadOnly] public NativeArray<int> CellStart, CellCount, Sorted;
            [ReadOnly] public NativeArray<float2> Friction;
            public float Dt;

            public void Execute(int i)
            {
                var p = Particles[i];
                Delta[i] = float3.zero;
                Stab[i] = float3.zero;
                if (p.Kind != Mass || p.Dead != 0 || (p.Flags & FlagAsleep) != 0) return;
                // Clods are irregular and interlock; smooth spheres with plain Coulomb friction (and no rolling resistance)
                // would spread into a puddle. Grain-on-grain friction is boosted so heaps stand near the angle of repose.
                var mu = Friction[math.min(p.Material, Friction.Length - 1)] * GrainFrictionBoost;
                var corr = float3.zero;
                var fric = float3.zero;
                var stab = float3.zero;
                var count = 0;
                var reach = (int)math.ceil((p.Radius + MaxRadius) / CellSize - 0.5f);
                reach = math.clamp(reach, 1, 2);
                var c0 = CellOf(p.Position);
                var dispI = p.Position - p.Previous;
                // Worst case bound: a freshly spawned, crowded clump must not turn into an O(n²) frame.
                var budget = MaxCandidates;
                for (var dz = -reach; dz <= reach; dz++)
                for (var dy = -reach; dy <= reach; dy++)
                for (var dx = -reach; dx <= reach; dx++)
                {
                    var h = Hash(c0 + new int3(dx, dy, dz));
                    var start = CellStart[h];
                    var n = math.min(CellCount[h], budget);
                    budget -= n;
                    for (var k = 0; k < n; k++)
                    {
                        var j = Sorted[start + k];
                        if (j == i) continue;
                        var q = Particles[j];
                        var d = p.Position - q.Position;
                        var rr = p.Radius + q.Radius;
                        var d2 = math.lengthsq(d);
                        if (d2 >= rr * rr || d2 < 1e-12f) continue;
                        var dist = math.sqrt(d2);
                        var normal = d / dist;
                        var pen = rr - dist;
                        var qAsleep = (q.Flags & FlagAsleep) != 0;
                        var share = qAsleep ? 1f : 0.5f;
                        corr += normal * (pen * share);

                        // Friction: cancel relative tangential motion up to µs·pen (stick), else slide with µk·pen.
                        var rel = dispI - (qAsleep ? float3.zero : q.Position - q.Previous);
                        // Overlap that was already there before this substep (spawned overlapping, pile settling) is fixed
                        // without turning into velocity; overlap from moving into each other is a proper inelastic contact.
                        var movedIn = math.max(0f, -math.dot(rel, normal));
                        stab += normal * (math.max(0f, pen - movedIn) * share);
                        var tangent = rel - math.dot(rel, normal) * normal;
                        var tl = math.length(tangent);
                        if (tl > 1e-7f)
                        {
                            if (tl < mu.x * pen) fric -= tangent * share;
                            else fric -= tangent * (share * math.min(mu.y * pen / tl, 1f));
                        }

                        // A grain hitting a sleeping pile fast wakes it (benign race: everyone writes 1).
                        if (qAsleep && math.lengthsq(rel) > 1.2f * 1.2f * Dt * Dt) Wake[j] = 1;
                        count++;
                    }
                }

                // Normal corrections are averaged (Jacobi, SOR 1.5); friction is the mean of what each contact asks for —
                // diluting it by the contact count too would let every heap creep flat.
                if (count > 0)
                {
                    var k = math.min(1f, 1.5f / count);
                    Delta[i] = corr * k + fric / count;
                    Stab[i] = stab * k;
                }
            }
        }

        [BurstCompile]
        private struct ApplyJob : IJobParallelFor
        {
            public NativeArray<SoilParticle> Particles;
            [ReadOnly] public NativeArray<float3> Delta, Stab;

            public void Execute(int i)
            {
                var d = Delta[i];
                if (math.lengthsq(d) <= 0f) return;
                var p = Particles[i];
                p.Position += d;
                p.Previous += Stab[i]; // pre-stabilisation: old overlaps don't launch grains (a heap never "explodes")
                p.Flags |= FlagContact;
                Particles[i] = p;
            }
        }

        [BurstCompile]
        private struct FinishJob : IJobParallelFor
        {
            public NativeArray<SoilParticle> Particles;
            public NativeArray<byte> Wake;
            public DensityField Field;
            [ReadOnly] public NativeArray<float2> Friction;
            public Capsule Capsule;
            public float Dt;
            public bool Last;
            public NativeQueue<int>.ParallelWriter Absorb;

            public void Execute(int i)
            {
                var p = Particles[i];
                if (Wake[i] != 0)
                {
                    Wake[i] = 0;
                    p.Flags &= unchecked((byte)~FlagAsleep);
                    p.Rest = 0f;
                }

                if (p.Dead != 0 || p.Kind == Homing)
                {
                    Particles[i] = p;
                    return;
                }

                if (p.Kind == Settle)
                {
                    Particles[i] = p; // it moves by itself (PredictJob)
                    return;
                }

                var asleep = (p.Flags & FlagAsleep) != 0;

                // The robot wades through: grains are pushed out of its capsule (and woken).
                var cp = Capsule.Penetration(p.Position, p.Radius, out var cn);
                if (cp > 0f)
                {
                    p.Position += cn * cp;
                    p.Position.y += cp * 0.3f; // kicked up a little, not just shoved
                    if (asleep)
                    {
                        p.Flags &= unchecked((byte)~FlagAsleep);
                        p.Previous = p.Position - cn * cp; // gets the push as velocity
                        asleep = false;
                    }

                    p.Rest = 0f;
                }

                if (asleep)
                {
                    p.Slept += Dt;
                    p.Previous = p.Position;
                    // Bottom-up: a grain gives its ground back only where it lies on the ground itself. One lying on other
                    // grains waits for them to go and then comes down (Step wakes it); one that has slept on with no
                    // ground under it is woken to fall. (Handing over wherever it slept left grains shrinking in the air.)
                    if (Last && p.Kind == Mass && p.Slept >= p.AbsorbAt)
                    {
                        if (Field.Touches(p.Position, p.Radius + TouchSkin, out _) || p.Age >= p.Life + 3f)
                        {
                            Absorb.Enqueue(i);
                        }
                        else if (p.Slept > p.AbsorbAt + 0.5f && Field.Penetration(p.Position, p.Radius + TouchSkin, out _) > 0f)
                        {
                            // Held up by ground that is not quite there (a part-filled cell): it will not come down by
                            // itself. It hands over; what is drawn of it then falls to the real surface.
                            Absorb.Enqueue(i);
                        }
                        else if (p.Slept > p.AbsorbAt + 2f)
                        {
                            p.Flags &= unchecked((byte)~FlagAsleep);
                            p.Rest = 0f;
                            p.Slept = p.AbsorbAt; // looked at again in two seconds
                        }
                    }

                    Particles[i] = p;
                    return;
                }

                // Final projection out of the ground with Coulomb friction on this substep's displacement.
                var pen = Field.Penetration(p.Position, p.Radius, out var n);
                if (pen > 0f) Project(ref p, pen, n, Friction[math.min(p.Material, Friction.Length - 1)]);

                p.Velocity = (p.Position - p.Previous) / Dt;
                if (p.Bounce > 0f)
                {
                    p.Velocity += p.Normal * p.Bounce;
                    p.Bounce = 0f;
                }

                // Tumble: rolling grains spin with their motion, flying ones keep their spin.
                if ((p.Flags & FlagContact) != 0)
                {
                    var roll = math.cross(new float3(0, 1, 0), p.Velocity) / math.max(p.Radius, 0.02f);
                    p.Spin = math.lerp(p.Spin, roll, 0.3f);
                }

                var spin = p.Spin * Dt;
                if (math.lengthsq(spin) > 1e-10f) p.Rotation = math.normalize(math.mul(p.Rotation, quaternion.Euler(spin)));

                // Touching = penetrating this substep, or within a centimetre of the ground: a grain resting on a slope is
                // pushed out a hair, and a substep's fall (~1 mm) may not bring it back in — its contact flickered, the
                // rest timer kept restarting and it hovered awake until the end of its life instead of settling.
                var contact = (p.Flags & FlagContact) != 0 || Field.Penetration(p.Position, p.Radius + ContactSkin, out _) > 0f;
                // A grain still fidgeting after a few seconds (perched on a heap's edge) is allowed to settle anyway.
                var still = 0.2f + 0.25f * math.max(0f, p.Age - 2.5f);
                if (contact && math.lengthsq(p.Velocity) < still * still) p.Rest += Dt;
                else p.Rest = 0f;

                if (p.Kind == Spray)
                {
                    // A crumb is drawn away only once it has come down (in flight it keeps its size, however long it
                    // falls — up to FallSeconds past its time, the safety for a bottomless drop).
                    var landed = (p.Flags & FlagLanded) != 0;
                    // (A crumb sinking in water falls apart there once its time is up: it is not waited for on the bottom.)
                    if (!landed && (p.Rest > 0.1f || p.Age >= p.Life + FallSeconds || (p.Age >= p.Life && Field.InLiquid(p.Position))))
                    {
                        p.Flags |= FlagLanded;
                        p.Life = p.Age + SettleSeconds;
                        landed = true;
                    }

                    if (landed && !contact && Field.Penetration(p.Position, p.Radius + 0.12f, out _) <= 0f)
                    {
                        // What it lay on has gone: a crumb in flight again, drawn away only once it has come down anew.
                        p.Flags &= unchecked((byte)~(FlagLanded | FlagHasTo));
                        p.Life = p.Age + 0.5f;
                        landed = false;
                    }

                    if (landed && p.Age >= p.Life) p.Dead = 1;
                }
                else if (Last && p.Rest > 0.1f && p.Slept >= p.AbsorbAt && Field.Touches(p.Position, p.Radius + TouchSkin, out _))
                {
                    // It has had its sleep (up on other grains that have since gone) and now lies on the ground: it goes
                    // at once, without a second wait — a heap settles layer by layer, not in fits.
                    Absorb.Enqueue(i);
                }
                else if (p.Rest > 0.3f)
                {
                    p.Flags |= FlagAsleep;
                    p.Velocity = float3.zero;
                    p.Rest = 0f;
                }
                else if (Last && p.Age >= p.Life)
                {
                    Absorb.Enqueue(i); // never lose ground: whatever is still jittering at end of life lands where it is
                }

                Particles[i] = p;
            }
        }

        [BurstCompile]
        private struct InstanceJob : IJob
        {
            [ReadOnly] public NativeArray<SoilParticle> Particles;
            [WriteOnly] public NativeArray<GrainInstance> Instances;
            public int Count;
            public NativeArray<long> Stats;

            public void Execute()
            {
                long mass = 0, units = 0, going = 0;
                for (var i = 0; i < Count; i++)
                {
                    var p = Particles[i];
                    var scale = p.Radius * 2.3f; // unit clod mesh (radius ≈ 0.45) → visual size ≈ collision size
                    var landed = (p.Flags & FlagLanded) != 0 && (p.Kind == Settle || p.Kind == Spray);
                    var q = p.Rotation.value;
                    var h = math.f32tof16(q);
                    var seed = (uint)p.Seed; // not the index: grains get compacted, the look must stay with the grain
                    var position = p.Position;
                    // Broken ground is never one size: each grain keeps its own size factor (drawn only — the physics
                    // stays on the collision radius). Flying crumbs range widely, mostly small with a few big chunks;
                    // resting ground grains vary less (they lie packed) and small ones sit down onto what carries them.
                    var x = (math.hash(new uint2(seed, 911u)) & 1023u) / 1023f;
                    var wet = (uint)p.Wet;
                    if (p.Kind == Mass || p.Kind == Settle)
                    {
                        var f = 0.7f + 0.7f * math.pow(x, 1.5f);
                        scale *= f;
                        position.y -= math.max(0f, 1f - f) * p.Radius * 0.9f;
                        units += p.Units; // a settling grain still holds what it has not handed over yet
                        if (p.Kind == Mass) mass++;
                    }
                    else if ((p.Look & LookFragment) == 0)
                    {
                        scale *= 0.4f + 1.5f * x * x;
                    }

                    var melt = 0u;
                    if (landed)
                    {
                        going++;
                        // Going into the ground. It keeps its size: first it comes down onto the ground as it is drawn
                        // (To, found by the grain system against the mesh; without it, where the density says the
                        // ground is), then it flattens along the ground's normal until it lies in it like a pat, dries,
                        // and the shader takes its picture over to the ground's. (It used to shrink where it lay.)
                        var since = SinceLanded(p);
                        var melted = Melted(since);
                        var n = math.normalizesafe(p.Normal, new float3(0, 1, 0));
                        var reach = scale * MeshRadius;
                        var surface = (p.Flags & FlagHasTo) != 0 ? p.To : p.Position - n * p.Radius;
                        // Its centre ends a little under the surface, so the pat is bedded in, not laid on top.
                        var rest = surface + n * (reach * GrainInstance.Thickness(melted) * 0.55f - 0.004f * melted);
                        var down = math.saturate(since / DropSeconds);
                        position = math.lerp(position, rest, down * down); // falls the last centimetres, speeding up
                        wet = (uint)(p.Wet * (1f - melted));
                        melt = GrainInstance.PackMelt(melted, n);
                    }

                    Instances[i] = new GrainInstance
                    {
                        Position = position,
                        Scale = scale,
                        Rotation = new uint2(h.x | (h.y << 16), h.z | (h.w << 16)),
                        Packed = math.min(p.Material, 7u) | ((uint)(p.Look & 3) << 6) | (wet << 8) | (seed << 16) | ((uint)p.Variant << 24),
                        Melt = melt,
                    };
                }

                Stats[0] = mass;
                Stats[1] = units;
                Stats[2] = going;
            }
        }
    }
}
