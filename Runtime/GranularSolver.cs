using System;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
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
        /// <summary>
        /// How many grains' worth of ground this lump is (0 or 1: a single grain). A lump is one piece of ground — one
        /// body, drawn as one clod — until a hard blow breaks it into smaller ones.
        /// </summary>
        public byte Pieces;
        /// <summary>The speed of the blow that is breaking it (m/s), until it is broken up at the end of the step.</summary>
        public float Blow;
        /// <summary>
        /// A settling grain: the seconds of going flat it had done before it last lost the ground it lay on. It stays as
        /// flat as it had gone while it falls, and goes on from there where it lands.
        /// </summary>
        public float Flat;
        /// <summary>
        /// A grain going into the ground: the point of the ground it is drawn on and the normal it is drawn along. They
        /// follow <see cref="To"/> and <see cref="Normal"/> — what the host says of the ground as it draws it, or the
        /// density — smoothly: a mesh being rebuilt and eased under a clod hands it a new triangle, tilted by tens of
        /// degrees, from frame to frame, and the clod drawn straight on it shook.
        /// </summary>
        public float3 DrawnTo, DrawnNormal;
    }

    /// <summary>
    /// Clods. Thrown ground is not all single grains: some of it flies as lumps — bigger pieces that break into smaller
    /// ones where they land hard, and those into grains. With <see cref="Share"/> above 0,
    /// <see cref="GranularSolver.EmitVolume"/> makes some of the ground it throws into such lumps. A lump is one grain
    /// of the solver (bigger, heavier) until it breaks: it costs less than the grains it is made of.
    /// </summary>
    [Serializable]
    public struct ClumpSettings
    {
        /// <summary>The share of thrown ground that flies as lumps (0 = none: every grain flies alone).</summary>
        public float Share;
        /// <summary>Grains' worth of ground in a lump, from … to (picked at random for each one).</summary>
        public int MinPieces, MaxPieces;
        /// <summary>
        /// A lump breaks when it hits the ground (or grains lying still) faster than this (m/s) — for ground with no
        /// cohesion; each cell of height a material holds upright (its cohesion) adds <see cref="CohesionGain"/> of it.
        /// At this speed it breaks in two; at twice this speed, into single grains.
        /// </summary>
        public float BreakSpeed;
        public float CohesionGain;

        /// <summary>No lumps: every grain on its own (what the solver did before it knew of them).</summary>
        public static ClumpSettings None => default;

        /// <summary>A natural mix: about half the thrown ground in lumps of 3–10 grains that break up as they land.</summary>
        public static ClumpSettings Natural => new ClumpSettings { Share = 0.55f, MinPieces = 3, MaxPieces = 10, BreakSpeed = 2.6f, CohesionGain = 0.25f };
    }

    /// <summary>Per-instance data for the grain shader (32 bytes).</summary>
    public struct GrainInstance
    {
        public float3 Position;
        public float Scale;
        public uint2 Rotation;  // quaternion as 4 halves
        public uint Packed;     // layer 6 + look 2 | wet 8 | seed 8 | mesh variant 7 + coated 1 (GranularSolver.FlagCoated)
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
        /// <summary>The grain was coated (<see cref="GranularSolver.Coat"/>): the ground it gives back is coated too.</summary>
        public bool Coated;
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
        public const byte FlagAsleep = 1, FlagContact = 2, FlagHasTo = 4;
        /// <summary>
        /// Takes no part in the contacts between grains (it still lands on the ground): a lump too big for the grains'
        /// neighbour search. Such a lump breaks into pieces that do take part as soon as it touches the ground.
        /// </summary>
        public const byte FlagNoContacts = 8;
        /// <summary>A homing grain heaved up by the blade: it flies and tumbles under gravity (landing on the ground) until
        /// its turn comes, then is sucked in from wherever it lies.</summary>
        public const byte FlagHeave = 16;
        /// <summary>A settling grain or a crumb that has come down: it lies on the ground and is being drawn away there.</summary>
        public const byte FlagLanded = 32;
        /// <summary>A lump that took a blow hard enough to break it: broken up at the end of this step.</summary>
        public const byte FlagBreak = 64;
        /// <summary>
        /// Coated (glue, paint — what the host sprays on it: <see cref="Coat"/>). It keeps it when it breaks, while it goes
        /// into the ground and in a saved state; the ground it gives back is marked coated
        /// (<see cref="ParticleDeposit.Coated"/>), and it is drawn with the top bit of its instance's variant byte set.
        /// </summary>
        public const byte FlagCoated = 128;
        /// <summary>
        /// How fast an overlap that was there already is undone (m/s, each time it is looked at): ground that has grown
        /// under a grain lifts it, grains that lay into each other part — at this speed, not at once. (At once, a clod
        /// that had lain while the heap round it went into the ground hopped up by its own radius, and knocked its
        /// neighbours up with it.)
        /// </summary>
        private const float RiseSpeed = 0.15f;
        /// <summary>How fast a grain lying on the ground turns to the ground's slope under it (rad/s).</summary>
        private const float NormalTurn = 1.5f;
        /// <summary>
        /// How fast the point of the ground a grain is drawn on follows the ground (m/s): up and aside slowly (a clod does
        /// not hop or slide), down fast enough that it never hangs over ground that has sunk.
        /// </summary>
        private const float DrawnRise = 0.4f, DrawnAside = 0.4f, DrawnSink = 1.1f;

        /// <summary>The point a grain is drawn on, one substep nearer the ground's: aside and up slowly, down fast.</summary>
        private static float3 FollowGround(float3 drawn, float3 target, float dt)
        {
            var flat = MoveToward(new float3(drawn.x, 0f, drawn.z), new float3(target.x, 0f, target.z), DrawnAside * dt);
            var dy = target.y - drawn.y;
            var y = drawn.y + math.clamp(dy, -DrawnSink * dt, DrawnRise * dt);
            return new float3(flat.x, y, flat.z);
        }

        private static float3 MoveToward(float3 from, float3 to, float most)
        {
            var d = to - from;
            var len = math.length(d);
            return len <= most ? to : from + d * (most / len);
        }

        /// <summary>Turns a unit vector toward another by at most <paramref name="most"/> radians.</summary>
        private static float3 TurnToward(float3 from, float3 to, float most)
        {
            var cos = math.clamp(math.dot(from, to), -1f, 1f);
            var angle = math.acos(cos);
            if (angle <= most || angle < 1e-5f) return to;
            var axis = math.cross(from, to);
            if (math.lengthsq(axis) < 1e-10f) axis = math.cross(from, math.abs(from.y) < 0.9f ? new float3(0, 1, 0) : new float3(1, 0, 0));
            return math.normalize(math.rotate(quaternion.AxisAngle(math.normalize(axis), most), from));
        }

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
        private readonly GroundPalette _palette;
        private readonly float _unitVolume;
        private NativeArray<SoilParticle> _particles;
        private NativeArray<float3> _delta, _stab;
        private NativeArray<byte> _wake;
        private NativeArray<float> _hit; // how fast a lump ran into grains lying still (m/s, this substep; 0 = it did not)
        private NativeArray<int> _cellStart, _cellCount, _sorted;
        private NativeArray<int> _cellOfGrain; // each grain's cell in the hash (−1: not in it), this substep
        private NativeArray<NearGrain> _near;  // what a neighbour needs to know of a grain, in the order of the hash's cells
        private NativeArray<int> _hashed;      // [0]: how many grains are in the hash
        private NativeArray<float2> _friction;
        private NativeArray<byte> _rigid;
        private NativeQueue<int> _absorb;
        private NativeQueue<ParticleImpact> _impacts;
        private NativeList<ParticleDeposit> _deposits;
        private NativeList<float4> _left; // grains that gave their ground back this step (position, radius)
        private NativeQueue<ParticleDeposit> _trickle; // ground handed over little by little by grains going into it
        private uint _seed = 1;
        private NativeArray<float> _breakSpeed;
        private NativeArray<long> _stats;

        public GranularSolver(VoxelGrid grid, GroundPalette palette, int capacity)
        {
            _grid = grid;
            Capacity = capacity;
            _unitVolume = grid.VoxelSize * grid.VoxelSize * grid.VoxelSize / 255f;
            _particles = new NativeArray<SoilParticle>(capacity, Allocator.Persistent);
            _delta = new NativeArray<float3>(capacity, Allocator.Persistent);
            _stab = new NativeArray<float3>(capacity, Allocator.Persistent);
            _wake = new NativeArray<byte>(capacity, Allocator.Persistent);
            _hit = new NativeArray<float>(capacity, Allocator.Persistent);
            _sorted = new NativeArray<int>(capacity, Allocator.Persistent);
            _cellOfGrain = new NativeArray<int>(capacity, Allocator.Persistent);
            _near = new NativeArray<NearGrain>(capacity, Allocator.Persistent);
            _hashed = new NativeArray<int>(1, Allocator.Persistent);
            _cellStart = new NativeArray<int>(TableSize, Allocator.Persistent);
            _cellCount = new NativeArray<int>(TableSize, Allocator.Persistent);
            _absorb = new NativeQueue<int>(Allocator.Persistent);
            _impacts = new NativeQueue<ParticleImpact>(Allocator.Persistent);
            _deposits = new NativeList<ParticleDeposit>(1024, Allocator.Persistent);
            _left = new NativeList<float4>(256, Allocator.Persistent);
            _trickle = new NativeQueue<ParticleDeposit>(Allocator.Persistent);
            Instances = new NativeArray<GrainInstance>(capacity, Allocator.Persistent);
            _stats = new NativeArray<long>(8, Allocator.Persistent);
            // (The ground's collision takes a grain for smaller than half a cell: a lump is no bigger than that.)
            _lumpMaxRadius = Mathf.Min(0.3f, 0.44f * grid.VoxelSize);
            _palette = palette;
            _breakSpeed = new NativeArray<float>(palette.Hardness.Length, Allocator.Persistent);
            Clumps = ClumpSettings.None;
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

        /// <summary>
        /// Whether, and how, thrown ground flies in lumps (<see cref="ClumpSettings"/>). None by default: every grain
        /// flies alone, as before. Rock rubble never lumps.
        /// </summary>
        public ClumpSettings Clumps
        {
            get => _clumps;
            set
            {
                _clumps = value;
                // (Lumps made by hand — AddLump — with no settings given break like the natural mix.)
                var strength = value.BreakSpeed > 0f ? value : ClumpSettings.Natural;
                for (var i = 0; i < _breakSpeed.Length; i++)
                    _breakSpeed[i] = strength.BreakSpeed * (1f + Mathf.Max(0f, strength.CohesionGain) * _palette.Cohesion[i]);
            }
        }

        private ClumpSettings _clumps;
        private readonly float _lumpMaxRadius;

        /// <summary>Lumps alive now (as of the last <see cref="Step"/>), and how many grains' worth of ground is in them.</summary>
        public int ClumpCount { get; private set; }
        public int ClumpedGrains { get; private set; }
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

        /// <summary>Radius of a lump carrying <paramref name="units"/>: as a grain's, but allowed bigger.</summary>
        public float LumpRadiusFor(int units) =>
            Mathf.Min(_lumpMaxRadius, Mathf.Pow(units * _unitVolume * Packing * 3f / (4f * Mathf.PI), 1f / 3f));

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
            var first = Count;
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

            if (_clumps.Share > 0f && variantMask != 2 && _rigid[Mathf.Clamp(material, 0, _rigid.Length - 1)] == 0)
                LumpNeighbours(first, Count - first, spacing, ref r);
            return units;
        }

        /// <summary>
        /// Makes lumps of some of the grains [first, first + count): a random grain and grains that touch it — a random
        /// number of them — become one lump in their middle, carrying all their ground, until
        /// <see cref="ClumpSettings.Share"/> of the grains have gone into lumps.
        /// </summary>
        private void LumpNeighbours(int first, int count, float spacing, ref Unity.Mathematics.Random r)
        {
            if (count < 2) return;
            var want = Mathf.RoundToInt(count * Mathf.Clamp01(_clumps.Share));
            var min = Mathf.Max(2, _clumps.MinPieces);
            var max = Mathf.Clamp(_clumps.MaxPieces, min, 64);
            var touch = spacing * 1.25f;
            var members = new NativeList<int>(max, Allocator.Temp);
            var lumped = 0;
            for (var tries = 0; tries < count && lumped + min <= want; tries++)
            {
                var seed = first + r.NextInt(count);
                if (_particles[seed].Pieces != 0 || _particles[seed].Dead != 0) continue;
                var size = Mathf.Min(r.NextInt(min, max + 1), want - lumped);
                if (size < 2) break;
                members.Clear();
                members.Add(seed);
                // Grown through touching grains: each new piece touches one already in the lump.
                for (var m = 0; m < members.Length && members.Length < size; m++)
                {
                    var at = _particles[members[m]].Position;
                    for (var j = first; j < first + count && members.Length < size; j++)
                    {
                        var q = _particles[j];
                        if (q.Pieces != 0 || q.Dead != 0 || math.distancesq(q.Position, at) > touch * touch) continue;
                        var taken = false;
                        for (var k = 0; k < members.Length; k++) taken |= members[k] == j;
                        if (!taken) members.Add(j);
                    }
                }

                if (members.Length < 2) continue;
                // One lump in their middle, with all their ground and their mean speed; the others are gone.
                var lump = _particles[members[0]];
                var middle = float3.zero;
                var speed = float3.zero;
                var units = 0;
                for (var k = 0; k < members.Length; k++)
                {
                    var q = _particles[members[k]];
                    middle += q.Position;
                    speed += q.Velocity;
                    units += q.Units;
                    if (k == 0) continue;
                    q.Dead = 1;
                    _particles[members[k]] = q;
                }

                lump.Position = lump.Previous = middle / members.Length;
                lump.Velocity = speed / members.Length;
                lump.Units = (ushort)Mathf.Min(units, ushort.MaxValue);
                lump.Pieces = (byte)members.Length;
                lump.Radius = LumpRadiusFor(units) * r.NextFloat(0.92f, 1f);
                if (lump.Radius > MaxRadius) lump.Flags |= FlagNoContacts;
                _particles[members[0]] = lump;
                lumped += members.Length;
            }

            members.Dispose();
            // The grains that went into lumps leave the pool at once (they are the last in it: the rest keep their order).
            var n = first;
            for (var i = first; i < first + count; i++)
            {
                if (_particles[i].Dead != 0) continue;
                if (n != i) _particles[n] = _particles[i];
                n++;
            }

            Count = n;
        }

        /// <summary>
        /// Adds one lump of <paramref name="pieces"/> grains' worth of ground (<paramref name="units"/> in all). Returns
        /// its index, or -1 when the pool is full.
        /// </summary>
        public int AddLump(Vector3 position, Vector3 velocity, int material, int pieces, int units, byte wet = 0)
        {
            var radius = LumpRadiusFor(units);
            var i = Add(position, velocity, material, Mass, radius, 12f, units, wet);
            if (i < 0) return -1;
            var p = _particles[i];
            p.Pieces = (byte)Mathf.Clamp(pieces, 2, 64);
            if (radius > MaxRadius) p.Flags |= FlagNoContacts;
            _particles[i] = p;
            return i;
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
                    _deposits.Add(new ParticleDeposit { Cell = DropCell(p.Position), Material = p.Material, Units = p.Units, Coated = (p.Flags & FlagCoated) != 0 });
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
                if (p.Units > 0) _deposits.Add(new ParticleDeposit { Cell = DropCell(p.Position), Material = p.Material, Units = p.Units, Coated = (p.Flags & FlagCoated) != 0 });
                p.Dead = 2;
                _particles[i] = p;
            }

            Compact();
        }

        /// <summary>
        /// Coats the grains and lumps touching a sphere (<see cref="FlagCoated"/>): glue or paint sprayed on them. Returns
        /// how many were newly coated.
        /// </summary>
        public int Coat(Vector3 center, float radius)
        {
            var n = 0;
            for (var i = 0; i < Count; i++)
            {
                var p = _particles[i];
                if (p.Dead != 0 || (p.Flags & FlagCoated) != 0) continue;
                var reach = radius + p.Radius;
                if (math.distancesq(p.Position, center) > reach * reach) continue;
                p.Flags |= FlagCoated;
                _particles[i] = p;
                n++;
            }

            return n;
        }

        /// <summary>The cell a grain falls into: straight down to the first ground below it (<see cref="DropCellIn"/>).</summary>
        private int DropCell(float3 p)
        {
            var g = _grid;
            var c = (int3)math.round((p - (float3)Origin) / g.VoxelSize);
            return DropCellIn(g.NativeDensity, g.SizeX, g.SizeY, g.SizeZ, c);
        }

        /// <summary>How far (cells) a buried grain's ground looks round for the open place it comes out at.</summary>
        public const int BuriedReach = 3;

        /// <summary>
        /// What a cell across costs a buried grain's ground, against a cell of climb (1): under up to this many cells of
        /// ground it lifts the cover in its own column (as rubble settling in a heap does); only from under more is it
        /// squeezed sideways. (At 2, ground from the bottom of a settling heap went down beside it, lifting the grains lying
        /// there again and again: a heap that should have come to rest kept stirring.)
        /// </summary>
        public const int SidewaysCost = 4;

        /// <summary>
        /// The cell a grain's ground goes into, from the cell <paramref name="c"/> it is in. In the air: straight down to the
        /// first ground under it. Buried (the ground slid over it while it lay): the lowest open place close by — where it
        /// would come out if it were squeezed up — and not the top of its own column: there thousands of clods buried in
        /// one crater stacked all their ground into one column, a tower up to the top of the world.
        /// </summary>
        public static int DropCellIn(NativeArray<byte> density, int sizeX, int sizeY, int sizeZ, int3 c)
        {
            c.x = math.clamp(c.x, 0, sizeX - 1);
            c.z = math.clamp(c.z, 0, sizeZ - 1);
            c.y = math.clamp(c.y, 1, sizeY - 2);
            var layer = sizeX * sizeZ;
            var here = (c.y * sizeZ + c.z) * sizeX + c.x;
            if (density[here] < VoxelGrid.Iso)
            {
                while (c.y > 1 && density[here - layer] < VoxelGrid.Iso)
                {
                    c.y--;
                    here -= layer;
                }

                return here;
            }

            // Buried: of the columns round it (nearest rings first), the one whose open cell costs least to reach — a cell of
            // climb counting one, a cell across <see cref="SidewaysCost"/>. As real ground does: a body under a thin cover
            // lifts the cover over it (its own column); under a tall one, it is squeezed out sideways where the ground is low.
            var best = -1;
            var bestR = 0;
            var bestCost = int.MaxValue;
            for (var r = 0; r <= BuriedReach; r++)
            {
                if (r * SidewaysCost >= bestCost) break; // farther rings can't do better than what is found
                for (var dz = -r; dz <= r; dz++)
                for (var dx = -r; dx <= r; dx++)
                {
                    if (math.max(math.abs(dx), math.abs(dz)) != r) continue;
                    int x = c.x + dx, z = c.z + dz;
                    if (x < 0 || z < 0 || x >= sizeX || z >= sizeZ) continue;
                    var y = c.y;
                    var i = (y * sizeZ + z) * sizeX + x;
                    while (y < sizeY - 2 && density[i] >= VoxelGrid.Iso)
                    {
                        y++;
                        i += layer;
                    }

                    if (density[i] >= VoxelGrid.Iso) continue; // ground to the top: no way out here
                    while (y > 1 && density[i - layer] < VoxelGrid.Iso)
                    {
                        y--;
                        i -= layer;
                    }

                    var cost = math.max(0, y - c.y) + r * SidewaysCost;
                    if (cost >= bestCost) continue;
                    bestCost = cost;
                    best = i;
                    bestR = r;
                }
            }

            // Its own column: the cell it is in — the deposit fills the first cell there with room (a cell not packed full
            // is packed: ground goes in before it goes up). Handing it the first open cell above instead raised the surface
            // under a settling heap with every grain, lifting the grains lying on it again and again.
            return best >= 0 && bestR > 0 ? best : here;
        }

        // ------------------------------------------------------------------ saving

        private const uint StateMagic = 0x4C475234; // "LGR4"
        private const int StateHeader = 16;

        /// <summary>
        /// Every grain as it is — in flight, lying, going into the ground, single or a lump — as bytes to keep with a
        /// saved grid, so a save needs no <see cref="AbsorbAll"/> (which stacks what was flying into columns of loose
        /// ground). Restored into a solver over the same grid (<see cref="Restore"/>), the grains go on from where they were.
        /// </summary>
        public unsafe byte[] Capture()
        {
            var size = UnsafeUtility.SizeOf<SoilParticle>();
            var bytes = new byte[StateHeader + Count * size];
            BitConverter.GetBytes(StateMagic).CopyTo(bytes, 0);
            BitConverter.GetBytes(size).CopyTo(bytes, 4);
            BitConverter.GetBytes(Count).CopyTo(bytes, 8);
            BitConverter.GetBytes(_seed).CopyTo(bytes, 12);
            if (Count > 0)
            {
                fixed (byte* to = &bytes[StateHeader])
                    UnsafeUtility.MemCpy(to, NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(_particles), (long)Count * size);
            }

            return bytes;
        }

        /// <summary>
        /// Puts back the grains <see cref="Capture"/> took (the grains there are now are dropped). False — and nothing
        /// is changed — when the bytes are not a state this solver can hold (another version, more grains than it has room for).
        /// </summary>
        public unsafe bool Restore(byte[] state)
        {
            var size = UnsafeUtility.SizeOf<SoilParticle>();
            if (state == null || state.Length < StateHeader) return false;
            if (BitConverter.ToUInt32(state, 0) != StateMagic || BitConverter.ToInt32(state, 4) != size) return false;
            var count = BitConverter.ToInt32(state, 8);
            var seed = BitConverter.ToUInt32(state, 12);
            if (count < 0 || count > Capacity || StateHeader + (long)count * size != state.Length) return false;

            // The grains are looked at before any is taken: a grain that is not one (a material that does not exist, a
            // place that is not a number) would be read past the tables by the jobs.
            var grains = new NativeArray<SoilParticle>(Mathf.Max(1, count), Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            if (count > 0)
            {
                fixed (byte* from = &state[StateHeader])
                    UnsafeUtility.MemCpy(NativeArrayUnsafeUtility.GetUnsafePtr(grains), from, (long)count * size);
            }

            for (var i = 0; i < count; i++)
            {
                var g = grains[i];
                var fine = g.Kind <= Settle && g.Material < _friction.Length && g.Radius > 0f && g.Radius < 10f
                           && math.all(math.isfinite(g.Position)) && math.all(math.isfinite(g.Previous)) && math.all(math.isfinite(g.Velocity))
                           && math.all(math.isfinite(g.Rotation.value)) && math.all(math.isfinite(g.Spin))
                           && math.all(math.isfinite(g.From)) && math.all(math.isfinite(g.To)) && math.all(math.isfinite(g.Normal))
                           && math.isfinite(g.Age) && math.isfinite(g.Life) && math.isfinite(g.Rest) && math.isfinite(g.Slept)
                           && math.isfinite(g.AbsorbAt) && math.isfinite(g.Bounce) && math.isfinite(g.Blow) && math.isfinite(g.Flat)
                           && math.all(math.isfinite(g.DrawnTo)) && math.all(math.isfinite(g.DrawnNormal));
                if (fine) continue;
                grains.Dispose();
                return false;
            }

            NativeArray<SoilParticle>.Copy(grains, _particles, count);
            grains.Dispose();
            Count = count;
            _seed = seed;
            _deposits.Clear();
            while (_absorb.TryDequeue(out _)) { }
            while (_trickle.TryDequeue(out _)) { }
            while (_impacts.TryDequeue(out _)) { }
            Compact(); // (counts the grains and the lumps; nothing is dead in a saved state)
            return true;
        }

        // ------------------------------------------------------------------ stepping

        public NativeQueue<ParticleImpact> Impacts => _impacts;

        /// <summary>Advances <paramref name="dt"/> seconds. Fills <see cref="Deposits"/>, <see cref="Impacts"/>, <see cref="Instances"/>.</summary>
        public void Step(float dt, float3 homingTarget, bool hasHomingTarget)
        {
            _deposits.Clear();
            // A step of no time (a host on pause hands on a frame time of 0) changes nothing: the grains' speeds are
            // their moves over the time, and over no time they are not numbers.
            if (!(dt > 0f)) return;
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
                    Particles = _particles, Field = field, Friction = _friction, BreakSpeed = _breakSpeed, Dt = h, Restitution = Restitution,
                    HomingTarget = homingTarget, HasHomingTarget = hasHomingTarget, Impacts = _impacts.AsParallelWriter(),
                    Trickle = _trickle.AsParallelWriter(), Last = last, GiveOver = GiveOver,
                }.Schedule(Count, 128);
                handle = new HashJob
                {
                    Particles = _particles, Count = Count, CellStart = _cellStart, CellCount = _cellCount, Sorted = _sorted, CellOfGrain = _cellOfGrain, Near = _near, Hashed = _hashed, Dt = h,
                }.Schedule(handle);
                for (var it = 0; it < math.max(1, Iterations); it++)
                {
                    if (it > 0) handle = new NearAgainJob { Particles = _particles, Sorted = _sorted, Hashed = _hashed, Near = _near, Dt = h }.Schedule(handle);
                    handle = new ContactJob
                    {
                        Particles = _particles, Delta = _delta, Stab = _stab, Wake = _wake, Hit = _hit, CellStart = _cellStart, CellCount = _cellCount,
                        Sorted = _sorted, Near = _near, Friction = _friction, BreakSpeed = _breakSpeed, Dt = h,
                    }.Schedule(Count, 64, handle);
                    handle = new ApplyJob { Particles = _particles, Delta = _delta, Stab = _stab, Hit = _hit }.Schedule(Count, 256, handle);
                }

                handle = new FinishJob
                {
                    Particles = _particles, Wake = _wake, Field = field, Friction = _friction, Capsule = capsule, Dt = h,
                    Absorb = _absorb.AsParallelWriter(), Last = last,
                }.Schedule(Count, 128, handle);
                handle.Complete();
            }


            // Ground handed over this step by the grains going into the ground (a little each, see PredictJob).
            if (!_trickle.IsEmpty()) new DrainJob { Queue = _trickle, Into = _deposits }.Run();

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
                    p.Pieces = 0;
                    p.Flat = 0f;
                    p.Slept = p.Units; // what it had to give (Units counts down)
                    p.Age = 0f;
                    p.Life = FallSeconds;
                    p.Velocity = float3.zero;
                    p.Rest = 0f;
                    p.Flags &= FlagCoated;
                }
                else
                {
                    // The pool is nearly full: new ground in flight matters more than the farewell.
                    _deposits.Add(new ParticleDeposit { Cell = DropCell(p.Position), Material = p.Material, Units = p.Units, Coated = (p.Flags & FlagCoated) != 0 });
                    p.Dead = 2;
                }

                _particles[i] = p;
            }

            // What lay on a grain that is gone has nothing under it any more: it wakes and comes down.
            if (_left.Length > 0)
                new WakeOnJob { Particles = _particles, Left = _left, CellStart = _cellStart, CellCount = _cellCount, Sorted = _sorted }.Run();
            // Lumps that took a blow break into smaller ones — as far as there is room for the pieces.
            _stats[6] = Count;
            new BreakJob
            {
                Particles = _particles, Stats = _stats, Capacity = _particles.Length - SettleReserve, BreakSpeed = _breakSpeed,
                UnitVolume = _unitVolume, LumpMaxRadius = _lumpMaxRadius, AbsorbDelay = AbsorbDelay,
            }.Run();
            Count = (int)_stats[6];

            Compact();
            if (Count > 0) new InstanceJob { Particles = _particles, Instances = Instances }.Schedule(Count, 512).Complete();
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
            return GoneFlat(p) > DropSeconds; // past coming down: it is being flattened into the ground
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
        private static float SinceLanded(in SoilParticle p) => p.Kind == Settle ? p.Age : SettleSeconds - (p.Life - p.Age);

        /// <summary>Seconds of going flat a grain on the ground has done in all (through every time it lay).</summary>
        private static float GoneFlat(in SoilParticle p)
        {
            var landed = (p.Flags & FlagLanded) != 0;
            if (p.Kind == Settle) return p.Flat + (landed ? p.Age : 0f);
            return landed ? SinceLanded(p) : 0f;
        }

        /// <summary>
        /// Where a grain going into the ground is drawn, from its place: the drawn point less the place, as it would be
        /// with no point found on the drawn ground (<see cref="SoilParticle.To"/>). It sits down by its size, then comes
        /// down onto the ground and is bedded into it as it goes flat.
        /// </summary>
        private static float3 GoingOffset(in SoilParticle p, float scale, float shift, float flat)
        {
            var melted = Melted(flat);
            var n = math.normalizesafe(p.DrawnNormal, new float3(0, 1, 0));
            var bed = scale * MeshRadius * GrainInstance.Thickness(melted) * 0.55f - 0.004f * melted;
            var down = math.saturate(flat / DropSeconds);
            var settle = n * (bed - p.Radius);
            settle.y = math.min(settle.y, -shift); // (it comes down onto the ground: never up, on however steep a slope)
            return -(1f - down * down) * new float3(0, shift, 0) + down * down * settle;
        }

        /// <summary>
        /// Where a grain is drawn, how big, how wet and how flat. <paramref name="shift"/>: how far below its place a
        /// grain of its size is drawn (small ones sit down onto what carries them).
        /// </summary>
        private static void Draw(in SoilParticle p, out float3 position, out float scale, out uint wet, out uint melt, out float shift)
        {
            scale = p.Radius * 2.3f; // unit clod mesh (radius ≈ 0.45) → visual size ≈ collision size
            var landed = (p.Flags & FlagLanded) != 0 && (p.Kind == Settle || p.Kind == Spray);
            var seed = (uint)p.Seed; // not the index: grains get compacted, the look must stay with the grain
            position = p.Position;
            shift = 0f;
            // Broken ground is never one size: each grain keeps its own size factor (drawn only — the physics
            // stays on the collision radius). Flying crumbs range widely, mostly small with a few big chunks;
            // resting ground grains vary less (they lie packed) and small ones sit down onto what carries them.
            var x = (math.hash(new uint2(seed, 911u)) & 1023u) / 1023f;
            wet = p.Wet;
            if (p.Kind == Mass || p.Kind == Settle)
            {
                var f = 0.7f + 0.7f * (x * math.sqrt(x)); // x^1.5
                scale *= f;
                shift = math.max(0f, 1f - f) * p.Radius * 0.9f;
                position.y -= shift;
            }
            else if ((p.Look & LookFragment) == 0)
            {
                scale *= 0.4f + 1.5f * x * x;
            }

            melt = 0u;
            var going = landed || (p.Kind == Settle && p.Flat > 0f);
            if (going)
            {
                // Going into the ground. It keeps its size: first it comes down onto the ground as it is drawn
                // (To, found by the grain system against the mesh; without it, where the density says the
                // ground is), then it flattens along the ground's normal until it lies in it like a pat, dries,
                // and the shader takes its picture over to the ground's. (It used to shrink where it lay.) How far it
                // has gone is counted through every time it lay: the ground may move from under it and it falls and
                // lies again, and it is drawn on from where it was — not whole again, not up again.
                var flat = GoneFlat(p);
                var melted = Melted(flat);
                var reach = scale * MeshRadius;
                var down = math.saturate(flat / DropSeconds);
                var start = p.Position - new float3(0, shift, 0);
                float3 n, rest;
                if (p.Kind == Settle)
                {
                    // On the ground it is drawn on, along the normal it is drawn along: both follow the ground smoothly.
                    n = math.normalizesafe(p.DrawnNormal, new float3(0, 1, 0));
                    rest = p.DrawnTo + n * (reach * GrainInstance.Thickness(melted) * 0.55f - 0.004f * melted);
                }
                else
                {
                    // A crumb: straight on what it is told, or on the density.
                    n = math.normalizesafe(p.Normal, new float3(0, 1, 0));
                    var surface = (p.Flags & FlagHasTo) != 0 ? p.To : p.Position - n * p.Radius;
                    rest = surface + n * (reach * GrainInstance.Thickness(melted) * 0.55f - 0.004f * melted);
                }

                rest.y = math.min(rest.y, start.y); // (it comes down onto the ground: never up, on however steep a slope)
                position = math.lerp(start, rest, down * down); // falls the last centimetres, speeding up
                wet = (uint)(p.Wet * (1f - melted));
                melt = GrainInstance.PackMelt(melted, n);
            }
        }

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

        /// <summary>Swap-removes dead grains (keeps the arrays dense) and counts what is left.</summary>
        private void Compact()
        {
            new CompactJob { Particles = _particles, Count = Count, Stats = _stats }.Run();
            Count = (int)_stats[0];
            MassCount = (int)_stats[1];
            UnitsInFlight = _stats[2];
            LandedCount = (int)_stats[3];
            ClumpCount = (int)_stats[4];
            ClumpedGrains = (int)_stats[5];
        }

        [BurstCompile]
        private unsafe struct CompactJob : IJob
        {
            public NativeArray<SoilParticle> Particles;
            public int Count;
            public NativeArray<long> Stats;

            public void Execute()
            {
                var grains = (SoilParticle*)NativeArrayUnsafeUtility.GetUnsafePtr(Particles);
                var n = Count;
                long mass = 0, units = 0, going = 0, lumps = 0, lumped = 0;
                for (var i = n - 1; i >= 0; i--)
                {
                    ref var p = ref grains[i];
                    if (p.Dead != 0)
                    {
                        n--;
                        if (i != n) p = grains[n]; // (the grain moved down was looked at already: it is alive and counted)
                        continue;
                    }

                    if (p.Kind == Mass || p.Kind == Settle)
                    {
                        units += p.Units; // a settling grain still holds what it has not handed over yet
                        if (p.Kind == Mass) mass++;
                        if (p.Kind == Mass && p.Pieces >= 2)
                        {
                            lumps++;
                            lumped += p.Pieces;
                        }
                    }

                    if ((p.Flags & FlagLanded) != 0 && (p.Kind == Settle || p.Kind == Spray)) going++;
                }

                Stats[0] = n;
                Stats[1] = mass;
                Stats[2] = units;
                Stats[3] = going;
                Stats[4] = lumps;
                Stats[5] = lumped;
            }
        }

        /// <summary>Hands what a queue holds over to a list (in Burst: a settling heap hands over thousands of crumbs a step).</summary>
        [BurstCompile]
        private struct DrainJob : IJob
        {
            public NativeQueue<ParticleDeposit> Queue;
            public NativeList<ParticleDeposit> Into;

            public void Execute()
            {
                while (Queue.TryDequeue(out var given)) Into.Add(given);
            }
        }

        public void Dispose()
        {
            if (_particles.IsCreated) _particles.Dispose();
            if (_delta.IsCreated) _delta.Dispose();
            if (_stab.IsCreated) _stab.Dispose();
            if (_wake.IsCreated) _wake.Dispose();
            if (_hit.IsCreated) _hit.Dispose();
            if (_sorted.IsCreated) _sorted.Dispose();
            if (_cellOfGrain.IsCreated) _cellOfGrain.Dispose();
            if (_near.IsCreated) _near.Dispose();
            if (_hashed.IsCreated) _hashed.Dispose();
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
            if (_breakSpeed.IsCreated) _breakSpeed.Dispose();
            if (_stats.IsCreated) _stats.Dispose();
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
            public int DropCell(float3 world) => DropCellIn(Density, SizeX, SizeY, SizeZ, (int3)math.round(ToVoxel(world)));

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
        private static void Project(ref SoilParticle p, float pen, float3 n, float2 mu, float dt)
        {
            // Only the part of the overlap the grain moved into this substep becomes (inelastic) velocity; overlap from the
            // ground growing under it (absorbed grains raise the surface) or from being born inside is resolved silently —
            // and gently (RiseSpeed).
            var movedIn = math.max(0f, -math.dot(p.Position - p.Previous, n));
            var extra = pen - movedIn;
            if (extra > 0f)
            {
                var rise = math.min(extra, RiseSpeed * dt);
                pen = movedIn + rise;
                p.Previous += n * rise;
            }

            p.Position += n * pen;
            p.Flags |= FlagContact;
            var disp = p.Position - p.Previous;
            var tangent = disp - math.dot(disp, n) * n;
            var tl = math.length(tangent);
            if (tl <= 1e-7f) return;
            if (tl < mu.x * pen) p.Position -= tangent;
            else p.Position -= tangent * math.min(mu.y * pen / tl, 1f);
        }

        /// <summary>
        /// A cell's place in the hash table. The cells of one row along x lie side by side in the table (the row is
        /// hashed, x is added): a grain looking for its neighbours hashes nine rows, not twenty-seven cells, and reads
        /// each row's three cells as one run.
        /// </summary>
        private static int Hash(int3 c) => (int)((RowHash(c.y, c.z) + (uint)c.x) & (TableSize - 1));
        private static uint RowHash(int y, int z) => math.hash(new int2(y, z));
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
            [ReadOnly] public NativeArray<float> BreakSpeed;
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
                Trickle.Enqueue(new ParticleDeposit { Cell = Field.DropCell(p.Position), Material = p.Material, Units = give, Coated = (p.Flags & FlagCoated) != 0 });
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
                        if (p.Flat + p.Age >= SettleSeconds)
                        {
                            Give(ref p, 1f);
                            p.Dead = 1; // gone into the ground
                            Particles[i] = p;
                            return;
                        }

                        if (Field.Touches(p.Position, p.Radius + 0.1f, out var under))
                        {
                            // Its ground goes into the grid as it goes flat: all of it by the time it is three quarters gone.
                            if (Last) Give(ref p, GiveOver > 0f ? (p.Flat + p.Age) / (SettleSeconds * GiveOver) : 1f);
                            // (The ground's normal under it is followed slowly: read anew every substep from ground that is
                            // changing — its own ground going into it — it swung about, and the pat with it.)
                            if ((p.Flags & FlagHasTo) == 0)
                                p.Normal = TurnToward(math.normalizesafe(p.Normal, new float3(0, 1, 0)), under, NormalTurn * Dt);
                            // What it is drawn on follows the ground — the host's, or the density's — smoothly.
                            var normal = math.normalizesafe(p.Normal, new float3(0, 1, 0));
                            var target = (p.Flags & FlagHasTo) != 0 ? p.To : p.Position - normal * p.Radius;
                            p.DrawnTo = FollowGround(p.DrawnTo, target, Dt);
                            p.DrawnNormal = TurnToward(math.normalizesafe(p.DrawnNormal, normal), normal, NormalTurn * Dt);
                            Particles[i] = p;
                            return;
                        }

                        // The ground it lay on has gone from under it (a bank slid, the heap's own fresh ground settled):
                        // it falls and goes into the ground where it lands — never in the air where the ground was. It
                        // falls from where it was drawn and as flat as it had gone, and goes on going flat from there: it
                        // is one going-into-the-ground, however often the ground moves under it. (It was drawn whole again
                        // where it had been, and began anew: the clods of a settling heap hopped and blinked.)
                        Draw(in p, out var drawn, out var drawnScale, out _, out _, out var shift);
                        p.Flat += p.Age;
                        p.Flags &= unchecked((byte)~(FlagLanded | FlagHasTo));
                        p.Position = drawn - GoingOffset(p, drawnScale, shift, p.Flat); // (drawn from here, it is where it was)
                        p.DrawnTo = p.Position - math.normalizesafe(p.DrawnNormal, new float3(0, 1, 0)) * p.Radius;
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
                        // A grain that was going flat already keeps the normal it was being drawn along (it turns to the
                        // new ground slowly, as it lies); a fresh one takes the ground's.
                        if (p.Flat <= 0f)
                        {
                            p.Normal = ground;
                            p.DrawnNormal = ground;
                        }

                        p.DrawnTo = p.Position - math.normalizesafe(p.DrawnNormal, ground) * p.Radius;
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

                    // Falling as a pat (it was going flat when the ground went from under it): drawn where it falls.
                    if (!landed && p.Flat > 0f) p.DrawnTo = p.Position - math.normalizesafe(p.DrawnNormal, new float3(0, 1, 0)) * p.Radius;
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
                if (liquid && p.Pieces >= 2)
                {
                    p.Flags |= FlagBreak; // a lump of earth in water falls apart
                    p.Blow = float.MaxValue;
                }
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
                    Project(ref p, pen, n, Friction[math.min(p.Material, Friction.Length - 1)], Dt);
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

                        // A lump that lands hard enough breaks (at the end of the step) — and one too big to lie among
                        // the grains breaks however softly it lands, into pieces that can.
                        if (p.Pieces >= 2 && (-vn > BreakSpeed[math.min(p.Material, BreakSpeed.Length - 1)] || (p.Flags & FlagNoContacts) != 0))
                        {
                            p.Flags |= FlagBreak;
                            p.Blow = math.max(p.Blow, -vn);
                            p.Normal = n;
                        }

                        p.Spin *= 0.6f;
                    }

                    break;
                }

                Particles[i] = p;
            }
        }

        /// <summary>Counting sort of mass grains into the spatial hash (single job; each grain's cell is worked out once).</summary>
        [BurstCompile]
        private unsafe struct HashJob : IJob
        {
            [ReadOnly] public NativeArray<SoilParticle> Particles;
            public int Count;
            public NativeArray<int> CellStart, CellCount, Sorted, CellOfGrain, Hashed;
            public NativeArray<NearGrain> Near;
            public float Dt;

            public void Execute()
            {
                var near = (NearGrain*)NativeArrayUnsafeUtility.GetUnsafePtr(Near);
                var grains = (SoilParticle*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Particles);
                var counts = (int*)NativeArrayUnsafeUtility.GetUnsafePtr(CellCount);
                var starts = (int*)NativeArrayUnsafeUtility.GetUnsafePtr(CellStart);
                var cells = (int*)NativeArrayUnsafeUtility.GetUnsafePtr(CellOfGrain);
                var sorted = (int*)NativeArrayUnsafeUtility.GetUnsafePtr(Sorted);
                UnsafeUtility.MemClear(counts, TableSize * sizeof(int));

                for (var i = 0; i < Count; i++)
                {
                    ref readonly var p = ref grains[i];
                    if (p.Kind != Mass || p.Dead != 0 || (p.Flags & FlagNoContacts) != 0)
                    {
                        cells[i] = -1;
                        continue;
                    }

                    var h = Hash(CellOf(p.Position));
                    cells[i] = h;
                    counts[h]++;
                }

                var sum = 0;
                for (var c = 0; c < TableSize; c++)
                {
                    starts[c] = sum;
                    sum += counts[c];
                    counts[c] = 0;
                }

                for (var i = 0; i < Count; i++)
                {
                    var h = cells[i];
                    if (h < 0) continue;
                    var slot = starts[h] + counts[h]++;
                    sorted[slot] = i;
                    near[slot] = NearGrain.Of(in grains[i], NearGrain.StillSpeed * Dt);
                }

                Hashed[0] = sum;
            }
        }

        /// <summary>
        /// What a grain's neighbours read of it when they look for contacts, kept side by side in the order of the hash's
        /// cells: the grains of a cell are read one after another, not fetched from all over the pool.
        /// </summary>
        private struct NearGrain
        {
            public float3 Position;
            public float Radius;
            public float3 Move; // how far it moved this substep (nothing, if it sleeps)
            public uint Info;   // 1 = asleep, 2 = lying still (asleep, or hardly moving)

            /// <summary>Slower than this (m/s), a grain is as good as lying still for what lands on it.</summary>
            public const float StillSpeed = 0.6f;

            public static NearGrain Of(in SoilParticle p, float still)
            {
                var asleep = (p.Flags & FlagAsleep) != 0;
                var move = asleep ? float3.zero : p.Position - p.Previous;
                return new NearGrain
                {
                    Position = p.Position, Radius = p.Radius, Move = move,
                    Info = (asleep ? 1u : 0u) | (math.lengthsq(move) < still * still ? 2u : 0u),
                };
            }
        }

        /// <summary>Between two rounds of contacts: the grains have been moved, their neighbours' view of them is taken anew.</summary>
        [BurstCompile]
        private unsafe struct NearAgainJob : IJob
        {
            [ReadOnly] public NativeArray<SoilParticle> Particles;
            [ReadOnly] public NativeArray<int> Sorted, Hashed;
            public NativeArray<NearGrain> Near;
            public float Dt;

            public void Execute()
            {
                var grains = (SoilParticle*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Particles);
                for (var slot = 0; slot < Hashed[0]; slot++) Near[slot] = NearGrain.Of(in grains[Sorted[slot]], NearGrain.StillSpeed * Dt);
            }
        }

        [BurstCompile]
        private unsafe struct ContactJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<SoilParticle> Particles;
            [WriteOnly] public NativeArray<float3> Delta, Stab;
            [NativeDisableParallelForRestriction] public NativeArray<byte> Wake;
            [WriteOnly] public NativeArray<float> Hit;
            [ReadOnly] public NativeArray<int> CellStart, CellCount, Sorted;
            [ReadOnly] public NativeArray<NearGrain> Near;
            [ReadOnly] public NativeArray<float2> Friction;
            [ReadOnly] public NativeArray<float> BreakSpeed;
            public float Dt;

            public void Execute(int i)
            {
                ref readonly var p = ref ((SoilParticle*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Particles))[i];
                Delta[i] = float3.zero;
                Stab[i] = float3.zero;
                Hit[i] = 0f;
                var hit = 0f;
                var breakMove = p.Pieces >= 2 ? BreakSpeed[math.min(p.Material, BreakSpeed.Length - 1)] * Dt : float.MaxValue;
                if (p.Kind != Mass || p.Dead != 0 || (p.Flags & (FlagAsleep | FlagNoContacts)) != 0) return;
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
                var near = (NearGrain*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Near);
                var sorted = (int*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Sorted);
                // Worst case bound: a freshly spawned, crowded clump must not turn into an O(n²) frame.
                var budget = MaxCandidates;
                var starts = (int*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(CellStart);
                var counts = (int*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(CellCount);
                for (var dz = -reach; dz <= reach; dz++)
                for (var dy = -reach; dy <= reach; dy++)
                for (int cellsLeft = 2 * reach + 1, h = Hash(c0 + new int3(-reach, dy, dz)); cellsLeft > 0; h = 0)
                {
                    // The row's cells are one run of the table (two, where the row wraps round the table's end).
                    var run = math.min(cellsLeft, TableSize - h);
                    cellsLeft -= run;
                    var start = starts[h];
                    var n = math.min(starts[h + run - 1] + counts[h + run - 1] - start, budget);
                    budget -= n;
                    for (var k = 0; k < n; k++)
                    {
                        var j = sorted[start + k];
                        if (j == i) continue;
                        ref readonly var q = ref near[start + k];
                        var d = p.Position - q.Position;
                        var rr = p.Radius + q.Radius;
                        var d2 = math.lengthsq(d);
                        if (d2 >= rr * rr || d2 < 1e-12f) continue;
                        var dist = math.sqrt(d2);
                        var normal = d / dist;
                        var pen = rr - dist;
                        var qAsleep = (q.Info & 1u) != 0;
                        var share = qAsleep ? 1f : 0.5f;

                        // Friction: cancel relative tangential motion up to µs·pen (stick), else slide with µk·pen.
                        var rel = dispI - q.Move;
                        // Overlap that was already there before this substep (spawned overlapping, pile settling) is fixed
                        // without turning into velocity; overlap from moving into each other is a proper inelastic contact.
                        var movedIn = math.max(0f, -math.dot(rel, normal));
                        // Overlap that was there already is undone gently (RiseSpeed), not thrown apart at once.
                        var old = math.min(math.max(0f, pen - movedIn), RiseSpeed * Dt);
                        pen = math.min(pen, movedIn + old);
                        // A lump that comes down hard on grains lying still breaks as it does on the ground.
                        if (movedIn > breakMove && (q.Info & 2u) != 0) hit = math.max(hit, movedIn / Dt);
                        corr += normal * (pen * share);
                        stab += normal * (old * share);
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
                    Hit[i] = hit;
                }
            }
        }

        [BurstCompile]
        private struct ApplyJob : IJobParallelFor
        {
            public NativeArray<SoilParticle> Particles;
            [ReadOnly] public NativeArray<float3> Delta, Stab;
            [ReadOnly] public NativeArray<float> Hit;

            public void Execute(int i)
            {
                var d = Delta[i];
                if (math.lengthsq(d) <= 0f) return;
                var p = Particles[i];
                p.Position += d;
                p.Previous += Stab[i]; // pre-stabilisation: old overlaps don't launch grains (a heap never "explodes")
                p.Flags |= FlagContact;
                if (Hit[i] > 0f)
                {
                    p.Flags |= FlagBreak;
                    p.Blow = math.max(p.Blow, Hit[i]);
                }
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
                    if (p.Pieces >= 2)
                    {
                        p.Flags |= FlagBreak; // a body walking into a lump breaks it up
                        p.Blow = float.MaxValue;
                    }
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
                if (pen > 0f) Project(ref p, pen, n, Friction[math.min(p.Material, Friction.Length - 1)], Dt);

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

        /// <summary>
        /// Breaks the lumps that took a blow this step. A lump becomes several smaller ones — two at the speed that just
        /// breaks it, single grains at twice that speed (and in water, or pushed by a body) — which share its ground to
        /// the unit, start inside the room it took and fly apart with a part of the blow's speed. A lump too big to lie
        /// among the grains breaks at least into pieces that can. With no room in the pool for the pieces it stays whole.
        /// </summary>
        [BurstCompile]
        private unsafe struct BreakJob : IJob
        {
            public NativeArray<SoilParticle> Particles;
            public NativeArray<long> Stats; // [6]: the number of grains, in and out
            [ReadOnly] public NativeArray<float> BreakSpeed;
            public int Capacity;
            public float UnitVolume, LumpMaxRadius;
            public float2 AbsorbDelay;

            private float RadiusFor(int units) => math.min(LumpMaxRadius, math.pow(units * UnitVolume * Packing * 3f / (4f * math.PI), 1f / 3f));

            public void Execute()
            {
                var grains = (SoilParticle*)NativeArrayUnsafeUtility.GetUnsafePtr(Particles);
                var was = (int)Stats[6];
                var n = was;
                for (var i = 0; i < was; i++)
                {
                    ref var p = ref grains[i];
                    if ((p.Flags & FlagBreak) == 0) continue;
                    p.Flags &= unchecked((byte)~FlagBreak);
                    var blow = p.Blow;
                    p.Blow = 0f;
                    int pieces = p.Pieces;
                    if (pieces < 2 || p.Dead != 0 || p.Kind != Mass) continue;

                    // Into how many: all its grains when it falls apart; else by how hard the blow was.
                    var strength = BreakSpeed[math.min(p.Material, BreakSpeed.Length - 1)];
                    var parts = blow >= float.MaxValue ? pieces : (int)math.round(math.lerp(2f, pieces, math.saturate(blow / strength - 1f)));
                    parts = math.clamp(parts, 2, pieces);
                    // Each part small enough to lie among the grains, if that takes more of them.
                    while (parts < pieces && RadiusFor((p.Units + parts - 1) / parts) > MaxRadius) parts++;
                    if (n + parts - 1 > Capacity) continue; // no room: it stays as it is

                    var parent = p;
                    var ground = math.normalizesafe(parent.Normal, new float3(0, 1, 0));
                    var fromGround = blow < float.MaxValue;
                    var burst = fromGround ? math.min(blow, 2f * strength) * 0.3f : 0.25f;
                    var unitsLeft = (int)parent.Units;
                    var piecesLeft = pieces;
                    for (var k = 0; k < parts; k++)
                    {
                        var child = parent;
                        var h = math.hash(new uint3(parent.Seed, (uint)k, (uint)pieces * 31u + parent.Units));
                        var r = new Unity.Mathematics.Random(h | 1u);
                        // Its share of the lump: the grains as evenly as they go, the ground in proportion — to the unit.
                        var share = (piecesLeft + (parts - k) - 1) / (parts - k);
                        var units = k == parts - 1 ? unitsLeft : (int)math.round(unitsLeft * (share / (float)piecesLeft));
                        units = math.clamp(units, 0, unitsLeft);
                        unitsLeft -= units;
                        piecesLeft -= share;
                        child.Units = (ushort)units;
                        child.Pieces = (byte)(share >= 2 ? share : 0);
                        child.Radius = RadiusFor(units) * r.NextFloat(0.92f, 1f);
                        child.Flags = (byte)((child.Pieces >= 2 && child.Radius > MaxRadius ? FlagNoContacts : 0) | (parent.Flags & FlagCoated));
                        // Where: round the middle of the room the lump took (evenly spread directions, turned as the lump
                        // was), on the side away from what it hit.
                        var t = (k + 0.5f) / parts;
                        var up = 1f - 2f * t;
                        var ring = math.sqrt(math.max(0f, 1f - up * up));
                        var angle = k * 2.3999632f;
                        var dir = math.rotate(parent.Rotation, new float3(ring * math.cos(angle), up, ring * math.sin(angle)));
                        if (fromGround) dir -= 2f * math.min(0f, math.dot(dir, ground)) * ground;
                        var reach = math.max(0f, parent.Radius - child.Radius);
                        child.Position = parent.Position + dir * (reach * 0.85f);
                        child.Previous = child.Position;
                        child.Velocity = parent.Velocity + dir * (burst * r.NextFloat(0.5f, 1f));
                        child.Rotation = r.NextQuaternionRotation();
                        child.Spin = r.NextFloat3Direction() * r.NextFloat(2f, 10f);
                        child.Seed = (byte)(h >> 24);
                        child.AbsorbAt = math.lerp(AbsorbDelay.x, AbsorbDelay.y, r.NextFloat());
                        child.Rest = 0f;
                        child.Slept = 0f;
                        child.Bounce = 0f;
                        if (k == 0) grains[i] = child;
                        else grains[n++] = child;
                    }
                }

                Stats[6] = n;
            }
        }

        [BurstCompile]
        private unsafe struct InstanceJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<SoilParticle> Particles;
            [WriteOnly] public NativeArray<GrainInstance> Instances;

            public void Execute(int i)
            {
                {
                    ref readonly var p = ref ((SoilParticle*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Particles))[i];
                    Draw(in p, out var position, out var scale, out var wet, out var melt, out _);
                    var h = math.f32tof16(p.Rotation.value);
                    var seed = (uint)p.Seed;

                    Instances[i] = new GrainInstance
                    {
                        Position = position,
                        Scale = scale,
                        Rotation = new uint2(h.x | (h.y << 16), h.z | (h.w << 16)),
                        // Variant: shape class in the low 7 bits, coated in the top one.
                        Packed = math.min(p.Material, 7u) | ((uint)(p.Look & 3) << 6) | (wet << 8) | (seed << 16)
                                 | ((uint)((p.Variant & 127) | ((p.Flags & FlagCoated) != 0 ? 128 : 0)) << 24),
                        Melt = melt,
                    };
                }
            }
        }
    }
}
