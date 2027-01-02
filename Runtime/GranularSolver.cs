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
        /// <summary>m/s. One that sleeps has none of its own: <c>y</c> is how fast what it lies on carried it down in the last step (0: it lies still).</summary>
        public float3 Velocity;
        public quaternion Rotation;
        public float3 Spin;
        /// <summary>
        /// The homing curve. A grain that has come out of the ground (<see cref="GranularSolver.ComeUp"/>): <c>From</c> is how far off its place it was
        /// drawn first, in the ground. One that lies and goes into the ground: where <see cref="DrawnTo"/> was when the last step began.
        /// </summary>
        public float3 From, To;
        public float Radius;
        public float Age;
        public float Life;
        public float Rest;      // seconds slow while touching something (→ asleep)
        public float Slept;     // total seconds asleep (→ absorbed); a wake-up doesn't reset it
        /// <summary>Seconds asleep before the grain turns back into voxels. A homing piece heaved up: its age when it broke out. One that falls to go into the ground: how far that is from it (m).</summary>
        public float AbsorbAt;
        public float Bounce;    // pending restitution along Normal (applied after the substep)
        public float3 Normal;
        public ushort Units;
        public byte Material;
        public byte Kind;
        public byte Flags;
        public byte Wet;        // 0..255 darker / glossier
        public byte Variant;    // shape class: 0 clod, 1 flake, 2 stone (low 2 bits; the shape within it comes from Seed); over it the piece of the shape it is (SetFracture)
        public byte Seed;       // fixed at birth: picks the mesh within the class and the texture patch
        /// <summary>How it looks (<see cref="LookIntact"/>, <see cref="LookTurf"/>); 0 = loose spoil.</summary>
        public byte Look;
        public byte Dead;       // 1 = remove, 2 = absorbed (deposit queued)
        /// <summary>
        /// How many grains' worth of ground this lump is (0 or 1: a single grain). A lump is one piece of ground — one
        /// body, drawn as one clod — until a hard blow breaks it into smaller ones.
        /// </summary>
        public byte Pieces;
        /// <summary>The speed of the blow that is breaking it (m/s), until it is broken up at the end of the step. One that lies and goes into the ground: <see cref="DrawnNormal"/> when the last step began, packed.</summary>
        public float Blow;
        /// <summary>
        /// A settling grain: the seconds of going flat it had done before it last lost the ground it lay on. It stays as
        /// flat as it had gone while it falls, and goes on from there where it lands. A crumb does the same.
        /// <para>Any other grain in flight: 1 and how far it is from the ground at least (m), once it has made a step; 0 before. So far it may be drawn
        /// on (<see cref="GranularSolver.EndStep"/>).</para>
        /// <para>One that sleeps: 1 and the speed (m/s) with which it may be drawn on with what carries it; 1: nothing does.</para>
        /// </summary>
        public float Flat;
        /// <summary>
        /// A grain or a crumb going into the ground: the point of the ground it is drawn on and the normal it is drawn along. They
        /// follow <see cref="To"/> and <see cref="Normal"/> — what the host says of the ground as it draws it, or the
        /// density — smoothly: a mesh being rebuilt and eased under a clod hands it a new triangle, tilted by tens of
        /// degrees, from frame to frame, and the clod drawn straight on it shook.
        /// <para>A grain in flight, or asleep: <c>DrawnTo</c> is where its last step began (<see cref="Previous"/>: where the last part of it did).</para>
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

    /// <summary>
    /// One piece of a lump shape's fracture tree (<see cref="GranularSolver.SetFracture"/>): where its centre lies in the
    /// whole lump's mesh (the mesh as drawn at scale 1) and its share of the whole's volume.
    /// </summary>
    public struct FracturePiece
    {
        public float3 Centre;
        public float Share;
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
        /// is drawn (the mesh is smoothed: it lies centimetres off the density the grains rest on), then to flatten into
        /// it and take its picture; at the end, when it is a thin pat, its edges draw in (<see cref="DrawInSeconds"/>).
        /// </summary>
        public const float SettleSeconds = 0.95f;
        public const float DropSeconds = 0.2f;
        /// <summary>
        /// The pat a grain has become draws in to nothing in the last so many seconds. (Loose earth on clay does not look like the clay it lies on: taken
        /// away as it lay, a brown pat as wide as a hand was gone from one frame to the next.)
        /// </summary>
        public const float DrawInSeconds = 0.25f;
        /// <summary>The longest a settling grain or a crumb past its time may go on falling before it is drawn away anyway.</summary>
        public const float FallSeconds = 6f;
        /// <summary>The longest step a host makes (below 30 frames a second its grains are slower, not wrong).</summary>
        private const float LongestStep = 1f / 30f;
        /// <summary>A resting grain this near the ground lies on it (and may give its ground back there), m.</summary>
        private const float TouchSkin = 0.03f;
        /// <summary>A sleeping grain this deep in a solid box wakes (the box came at it), m.</summary>
        private const float SolidSkin = 0.01f;
        /// <summary>
        /// How fast a grain a solid box came at is pushed out of it (m/s): a belt laid over clods shoves them aside at once
        /// (the ground growing under a grain lifts it gently, <see cref="RiseSpeed"/>).
        /// </summary>
        private const float SolidPushSpeed = 1.5f;
        /// <summary>Free slots kept for new grains: with fewer left, absorbed grains are removed at once.</summary>
        private const int SettleReserve = 512;

        /// <summary>How far gone into the ground a grain is, <paramref name="seconds"/> after it came to lie on it (0..1).</summary>
        public static float Melted(float seconds) => math.smoothstep(DropSeconds, SettleSeconds - DrawInSeconds * 0.6f, seconds);

        /// <summary>How much of its size a grain has, <paramref name="seconds"/> after it came to lie on the ground: all of it until it is flat (1..0).</summary>
        public static float Remains(float seconds) => 1f - math.smoothstep(SettleSeconds - DrawInSeconds, SettleSeconds, seconds);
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
        /// <summary>In so many seconds ground that broke up is seen coming out of the ground it was in (<see cref="ComeUp"/>).</summary>
        public const float ComeUpSeconds = 0.3f;

        /// <summary>A grain of ground (<see cref="Mass"/>) that pours out of something: <see cref="PourOut"/>. (The same bit is <see cref="FlagHeave"/> on a homing one.)</summary>
        public const byte FlagPours = FlagHeave;
        /// <summary>In so many seconds a grain that pours out of something is drawn growing to its size.</summary>
        public const float PourSeconds = 0.15f;

        /// <summary>
        /// Grains just added pour out of a mouth that is not seen (a robot's hopper, a chute): each is drawn growing to its size over <see cref="PourSeconds"/>. (In the open air
        /// a handful of clods stood before the eye from one frame to the next, others in every frame.) What they touch is not changed.
        /// </summary>
        public void PourOut(int first, int count)
        {
            count = math.min(count, Count - first);
            if (first < 0 || count <= 0) return;
            Wait();
            for (var i = first; i < first + count; i++)
            {
                var p = _particles[i];
                if (p.Kind != Mass) continue;
                p.Flags |= FlagPours;
                _particles[i] = p;
            }
        }

        /// <summary>From this share of its way on, what is sucked in goes into the intake: it is drawn smaller and smaller, and is nothing when it gets there.</summary>
        private const float SwallowedFrom = 0.75f;

        /// <summary>So deep in the ground a grain that comes out of it is drawn first (m).</summary>
        private const float Hidden = 0.04f;

        /// <summary>
        /// Lets grains just added (<paramref name="count"/> of them from <paramref name="first"/> on) be seen coming out of the ground, as that is drawn
        /// now: each is drawn wholly in it at first, the nearest way in, and on its own place after <see cref="ComeUpSeconds"/>. Where they are, and what
        /// they touch, is not changed. Grains of ground, and homing pieces heaved up first (<see cref="FlagHeave"/>) whose age is set already. A piece that is
        /// sucked in from where it is (its <c>From</c> set already) waits for its turn in the ground and comes out of it on its way.
        /// <para>Broken ground takes more room than whole ground, so its clods stand out of the surface they broke out of, over it and out of the side of a
        /// pit, and that surface is still whole: drawn there at once, a dozen of them stood on a lawn from one frame to the next.</para>
        /// </summary>
        public void ComeUp(int first, int count)
        {
            count = math.min(count, Count - first);
            if (first < 0 || count <= 0) return;
            Wait();
            new ComeUpJob { Particles = _particles, Field = Field(), First = first }.Run(count);
        }

        [BurstCompile]
        private struct ComeUpJob : IJobParallelFor
        {
            [NativeDisableParallelForRestriction] public NativeArray<SoilParticle> Particles;
            public DensityField Field;
            public int First;

            public void Execute(int i)
            {
                var p = Particles[First + i];
                if (p.Dead != 0 || (p.Kind != Mass && p.Kind != Homing)) return;
                Draw(in p, 0f, 0f, out var at, out var scale, out _, out _, out _);
                var v = Field.ToVoxel(at);
                var low = 0f; // (more than a cell over the ground: the way down to it first)
                if (!Field.Surface(v, out var distance, out _, out var normal))
                {
                    if (Field.SampleDrawn(v) >= VoxelGrid.Iso) return; // deep in it
                    low = 0.95f;
                    if (!Field.Surface(v - new float3(0f, low, 0f), out distance, out _, out normal)) return; // no ground there to come out of
                }

                var into = distance + (scale * MeshRadius + Hidden) / Field.VoxelSize;
                var hidden = (new float3(0f, -low, 0f) - normal * math.max(0f, into)) * Field.VoxelSize;
                if (p.Kind == Homing && (p.Flags & FlagHeave) == 0)
                {
                    p.Position += hidden;
                    p.Previous = p.DrawnTo = p.From = p.Position;
                }
                else
                {
                    p.From = hidden;
                    if (p.Kind == Homing) p.AbsorbAt = p.Age;
                }

                Particles[First + i] = p;
            }
        }

        /// <summary>How far off its place a grain coming out of the ground is drawn, <paramref name="ahead"/> seconds from now.</summary>
        private static float3 InGroundStill(in SoilParticle p, float ahead)
        {
            var heaved = p.Kind == Homing && (p.Flags & FlagHeave) != 0;
            if (p.Kind != Mass && !heaved) return float3.zero;
            var since = heaved ? p.Age - p.AbsorbAt : p.Age;
            return since < ComeUpSeconds ? p.From * (1f - math.smoothstep(0f, ComeUpSeconds, since + ahead)) : float3.zero;
        }

        /// <summary>
        /// From where a step has brought a grain to where it is <paramref name="ahead"/> seconds from then. Before the step's end: on the way it really went, so
        /// it is never seen where it has not been. After it: on by its speed, but no farther than the ground is from it. What lies does not move — but what
        /// came to lie within the step, later than the frame is, still falls. (A clod with the ground dug from under it was seen lying there up to 25 ms before
        /// it could be: 5 cm in one frame.) And what sleeps on grains that go into the ground comes down with them. (Drawn where the step had brought it, it came
        /// down by a centimetre in one frame and not at all in the next.)
        /// </summary>
        private static float3 Moved(in SoilParticle p, float ahead, float perSecond, int earlier)
        {
            var landed = (p.Flags & FlagLanded) != 0;
            if (p.Kind == Settle && (landed || ahead < 0f)) return new float3(0f, Higher(-p.Velocity.y, -ahead - (landed ? p.Age : 0f)), 0f);
            if (landed) return float3.zero;
            if ((p.Flags & FlagAsleep) != 0)
            {
                if (p.Velocity.y == 0f) return float3.zero; // (nothing carries it)
                return ahead < 0f ? (p.DrawnTo - p.Position) * math.min(-ahead * perSecond / (earlier + 1), 1f)
                    : new float3(0f, (1f - p.Flat) * ahead, 0f); // (carried down: on at the speed FinishJob says)
            }

            var going = p.Kind == Settle || FallsFlat(p);
            if (!going && p.Flat < 1f) return float3.zero; // (new: it has no way behind it yet)
            if (ahead < 0f)
            {
                if (going) return p.Velocity * ahead;
                var back = -ahead * perSecond;
                return back <= 1f ? (p.Previous - p.Position) * back
                    : math.lerp(p.Previous, p.DrawnTo, math.min((back - 1f) / math.max(earlier, 1), 1f)) - p.Position;
            }

            var way = (p.Kind == Homing && p.Age >= 0f ? (p.Position - p.Previous) * perSecond : p.Velocity) * ahead;
            var far = math.length(way);
            var free = going ? p.AbsorbAt : p.Flat - 1f;
            return far <= free ? way : way * (free / far);
        }

        /// <summary>
        /// How a grain is turned <paramref name="ahead"/> seconds from where a step has brought it: on by its spin, or back. (It was drawn as the step had turned
        /// it, past the frame's time: a clod in the air turned by a quarter in one frame and not at all in the next.) One that lies is not: what spin it has there
        /// is that of its fidgeting.
        /// </summary>
        private static quaternion Turned(in SoilParticle p, float ahead)
        {
            if ((p.Flags & (FlagAsleep | FlagLanded)) != 0) return p.Rotation;
            var spin = p.Spin;
            if (p.Kind == Homing)
            {
                if (p.Age >= 0f) spin *= 1f + 2f * math.saturate(p.Age / p.Life);
                else if ((p.Flags & FlagHeave) == 0) return p.Rotation; // (it waits where it broke off)
            }

            if (p.Flat < 1f && !FallsFlat(p) && p.Kind != Settle) return p.Rotation; // (new: no step has turned it yet)
            if ((p.Flags & FlagContact) != 0)
            {
                var t = math.saturate((math.lengthsq(p.Velocity) - 0.04f) * (1f / 0.21f)); // (from 0.2 m/s to 0.5)
                spin *= t * t * (3f - 2f * t);
            }

            // (So little in the time between a step and a frame that half the angle is as good as its tangent: off by a hundredth part at 20 rad/s. But made a turn again, no more and no
            // less: crumbs of a blast spin at a hundred, and were drawn half as wide.)
            return math.normalize(math.mul(p.Rotation, new quaternion(new float4(spin * (0.5f * ahead), 1f))));
        }

        /// <summary>A grain that lies and goes into the ground: a step begins, or it has just come to lie. From here on its ground moves (<see cref="Ground"/>).</summary>
        private static void Mark(ref SoilParticle p)
        {
            p.From = p.DrawnTo;
            p.Blow = PackUp(math.normalizesafe(p.DrawnNormal, new float3(0, 1, 0)));
        }

        /// <summary>
        /// What such a grain is drawn on follows the ground for <paramref name="dt"/> seconds (its age is that of their end): the host's (<see cref="SoilParticle.To"/>),
        /// or the density's — smoothly.
        /// </summary>
        private static void GoWithGround(ref SoilParticle p, float dt)
        {
            Follow(in p, 0f, dt, out var to, out var normal);
            p.DrawnTo = to;
            p.DrawnNormal = normal;
        }

        /// <summary>Where <see cref="GoWithGround"/> brings a grain's ground: in the last <paramref name="dt"/> seconds of the <paramref name="ahead"/> from now on.</summary>
        private static void Follow(in SoilParticle p, float ahead, float dt, out float3 to, out float3 normal)
        {
            var under = FaceUp(math.normalizesafe(p.Normal, new float3(0, 1, 0)));
            var was = math.normalizesafe(p.DrawnNormal, under);
            to = FollowGround(p.DrawnTo, (p.Flags & FlagHasTo) != 0 ? p.To : p.Position - under * p.Radius, dt);
            normal = TurnToward(was, under, NormalTurn * dt);
            if (p.Kind != Settle) return;
            // What lies on it only ever comes down: its top never rises. (It followed the ground rising under
            // it — its own ground going in, the drawn mesh easing up — and turned with the ground's normal, and
            // each lifted the clods lying on it a few millimetres; they dropped back as it went on going flat,
            // and the clods on a heap fidgeted all the while it went into the ground.) It catches up with the
            // ground as fast as it goes flat. (How high its top is over the ground: see SettlingCentre.)
            var flat = GoneFlat(p, ahead);
            float before = p.Radius * GrainInstance.Thickness(Melted(flat - dt)), after = p.Radius * GrainInstance.Thickness(Melted(flat));
            to.y -= math.max(to.y + after * (1f + SettleBed * normal.y) - p.DrawnTo.y - before * (1f + SettleBed * was.y), 0f);
        }

        /// <summary>
        /// The ground such a grain is drawn on <paramref name="ahead"/> seconds from where a step has brought it. Back (less than 0): on the way it went since the
        /// step of <paramref name="step"/> seconds began, or since the grain came to lie in it. On: as the next step will have it follow. (A step is begun before its
        /// frame's length is known, and reaches past it. Drawn on the ground of the step's end a clod on ground that sank or rose under it leapt by up to four
        /// centimetres in one frame, was still in the next, and went back in it by what it had gone flat: it trembled.)
        /// </summary>
        private static void Ground(in SoilParticle p, float ahead, float step, out float3 to, out float3 normal)
        {
            to = p.DrawnTo;
            normal = math.normalizesafe(p.DrawnNormal, new float3(0, 1, 0));
            if (ahead == 0f || (p.Flags & FlagLanded) == 0) return;
            if (ahead > 0f)
            {
                // That step is not known yet, only that it will be drawn along a straight line from here to where it ends. So is this, for the longest there is: one that is shorter goes no slower, and
                // whatever it is the grain is never drawn farther on than it will be a moment later. (Drawn on as fast as it can follow, what had a centimetre to go was there at once, and half the way back in the next frame.)
                var whole = math.max(step, LongestStep);
                Follow(in p, whole, whole, out var end, out var turned);
                var on = math.min(ahead / whole, 1f);
                to = math.lerp(to, end, on);
                normal = math.normalize(math.lerp(normal, turned, on));
                return;
            }

            if (!(p.Blow >= 1f && p.Blow < 2f)) return; // (a state of a version before 0.5.0: no step has been made with it yet)
            var lain = p.Kind == Settle ? p.Age : SinceLanded(p) - (p.Flat < 1f ? p.Flat : 0f);
            var back = math.min(-ahead / math.max(math.min(step, lain), 1e-5f), 1f);
            to = math.lerp(to, p.From, back);
            normal = math.normalize(math.lerp(normal, UnpackUp(p.Blow), back));
        }

        /// <summary>A unit vector that faces up in one number, from 1 to 2 (23 bits: to a tenth of a degree).</summary>
        private static float PackUp(float3 n)
        {
            var q = (uint2)math.round(math.saturate(n.xz * 0.5f + 0.5f) * new float2(4095f, 2047f));
            return math.asfloat(0x3F800000u | (q.x << 11) | q.y);
        }

        private static float3 UnpackUp(float packed)
        {
            var b = math.asuint(packed);
            var s = new float2((b >> 11) & 4095u, b & 2047u) / new float2(4095f, 2047f) * 2f - 1f;
            return new float3(s.x, math.sqrt(math.max(1f - math.lengthsq(s), 0f)), s.y);
        }

        /// <summary>
        /// How fast an overlap that was there already is undone (m/s, each time it is looked at): ground that has grown
        /// under a grain lifts it, grains that lay into each other part — at this speed, not at once. (At once, a clod
        /// that had lain while the heap round it went into the ground hopped up by its own radius, and knocked its
        /// neighbours up with it.)
        /// </summary>
        private const float RiseSpeed = 0.15f;
        /// <summary>
        /// A clod lying still that the ground has grown into this deep (a share of its radius) is swallowed by it: it goes
        /// into the ground where it lies (<see cref="Swallowed"/>).
        /// </summary>
        private const float SwallowDepth = 0.2f;
        /// <summary>
        /// Younger than this (s), a clod in the ground was born there (thrown out of a blast, crumbled out of a bank the
        /// drawn ground has not caught up with yet): it is lifted out gently, not swallowed.
        /// </summary>
        private const float SwallowAge = 0.6f;
        /// <summary>Slower than this (m/s), a clod in touch with the ground lies still on it.</summary>
        private const float SwallowStill = 0.3f;
        /// <summary>Friction of a grain on the robot's body (static = kinetic): smooth metal, a grain slides off a slope of 6°.</summary>
        private const float CapsuleFriction = 0.1f;
        /// <summary>The least lean of the robot's round top (the sine of its angle, 11°): nothing lies on its head.</summary>
        private const float CapsuleShed = 0.2f;
        /// <summary>The robot shoves a grain it comes at faster than this (m/s); slower, the grain only leans on it.</summary>
        private const float CapsuleShove = 0.25f;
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

        /// <summary>The least a lying grain's ground faces up (the y of its normal).</summary>
        private const float MinFaceUp = 0.3f;

        /// <summary>
        /// The ground a grain lies on is under it: its normal faces up. One that points sideways or down (a host's
        /// triangle seen from behind, a wall) is tipped up to <see cref="MinFaceUp"/> — drawn along a normal that points
        /// down, a clod going flat rose as it went.
        /// </summary>
        private static float3 FaceUp(float3 n)
        {
            if (n.y >= MinFaceUp) return n;
            var side = math.length(n.xz);
            if (side < 1e-4f) return new float3(0f, 1f, 0f);
            var s = math.sqrt(1f - MinFaceUp * MinFaceUp) / side;
            return new float3(n.x * s, MinFaceUp, n.z * s);
        }

        /// <summary>Turns a unit vector toward another by at most <paramref name="most"/> radians.</summary>
        private static float3 TurnToward(float3 from, float3 to, float most)
        {
            if (math.dot(from, to) >= 1f - 0.5f * most * most) return to; // (no farther than that: as good as always, and no arc cosine is asked)
            var axis = math.cross(from, to);
            if (math.lengthsq(axis) < 1e-10f) axis = math.cross(from, math.abs(from.y) < 0.9f ? new float3(0, 1, 0) : new float3(1, 0, 0));
            return math.normalize(math.rotate(quaternion.AxisAngle(math.normalize(axis), most), from));
        }

        /// <summary>Grain looks: a piece of the intact ground (its layer's own photo, like the cut it came from) and, on top
        /// of that, a sod top (a clod cut out of the lawn: grass on its upper face).</summary>
        public const byte LookIntact = 1, LookTurf = 2;
        /// <summary>A piece of a cracked bite: drawn at exactly its cell's size (no per-grain size jitter).</summary>
        public const byte LookFragment = 4;
        private const float ContactSkin = 0.01f;
        /// <summary>m: a grain this near another under it lies on it (a sleeping grain farther off than this has lost its hold).</summary>
        private const float SupportSkin = 0.02f;
        /// <summary>
        /// m/s: how fast a sleeping grain is carried down by the grains it lies on as they go into the ground (or settle):
        /// faster than they sink (a settling clod's top comes down at ~0.3 m/s), slower than a fall.
        /// </summary>
        private const float CarrySpeedMax = 0.6f;
        /// <summary>s: how softly one carried down by another that is carried itself makes up for what is between them.</summary>
        private const float CarrySeconds = 0.05f;
        /// <summary>
        /// How far a grain going into the ground is drawn bedded into it (share of its drawn size over the ground): it stays
        /// on the ground and goes flat from the top down, carrying what lies on it down with it, while the ground its own
        /// ground becomes rises under it. (At 0.55 it sank into the ground by half its size in its first fifth of a second:
        /// a heap going into the ground went down, out of sight, instead of turning into the ground where it lay.)
        /// </summary>
        internal const float SettleBed = 0.9f; // m: this close to the ground counts as touching it (rest detection)

        /// <summary>Density units carried by a standard grain: ~32 grains per 0.5 m voxel, Ø ≈ 16 cm.</summary>
        public const int UnitsPerGrain = 8;
        public const float MaxRadius = 0.16f;
        /// <summary>A grain's ball for its ground: ball volume = the loose ground it carries × this (a clod is packed tighter).</summary>
        private const float Packing = 0.75f;
        /// <summary>Over-relaxation of the averaged contact corrections (Jacobi with SOR).</summary>
        private const float ContactRelax = 1.5f;
        /// <summary>
        /// Most grains one looks at for its contacts in a substep (rows of the hash nearest first: see
        /// <see cref="RowOf"/>). A heap's middle holds up to ~200 round a grain, half of them going into the ground; at 96
        /// the rows read last — the side and the top — were never read there, and the heap's grains sank into each other.
        /// </summary>
        /// <summary>See <see cref="Iterations"/>: a grain the round before moved by less than this share of its radius is not
        /// looked at again.</summary>
        private const float AgainShare = 0.02f;
        private const int MaxCandidates = 160;
        private const float CellSize = 0.2f;
        private const int TableBits = 15;
        private const int TableSize = 1 << TableBits;

        /// <summary>
        /// Grains a worker takes at a time in the jobs that look at the ground (moving them, finishing their substep): few —
        /// one by the ground costs many times one in the air, and the last batch of a job held up the next.
        /// </summary>
        private const int LookBatch = 8;

        private readonly VoxelGrid _grid;
        private readonly GroundPalette _palette;
        private readonly float _unitVolume;
        private NativeArray<SoilParticle> _particles;
        private NativeArray<float3> _delta, _stab;
        private NativeArray<byte> _wake;
        private NativeArray<float> _hit; // how fast a lump ran into grains lying still (m/s, this substep; 0 = it did not)
        /// <summary>
        /// Where each grain's move this substep ended clear of the ground, and its clearance there (m): x is not a number
        /// where it did not (it hit the ground, or did not move by itself).
        /// </summary>
        private NativeArray<float4> _groundSeen;
        /// <summary>Per grain: the ground under a grain lying and going in, looked at once a step (see <see cref="PredictJob.Lying"/>).</summary>
        private NativeArray<float4> _lying;
        /// <summary>
        /// Per grain, this step: where a look found it clear of the ground as it is drawn, and by how much (m; x not a number:
        /// none) — its later looks this step answer from it while it has not moved out of that (see
        /// <see cref="DensityField.Penetration(float3, float, out float3, out float, ref float4)"/>).
        /// </summary>
        private NativeArray<float4> _clearSeen;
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
        /// <summary>One number: did anything of this step break a lump? (Most steps break none, and then nobody has to look through all the grains for it.)</summary>
        private NativeArray<int> _breaks;
        /// <summary>What <see cref="EmitJob"/> reads and hands back: the number of grains, the seed, the units left over.</summary>
        private NativeArray<uint> _emit;
        /// <summary>Handed to the jobs for a grid that draws no <see cref="VoxelGrid.NativeVertex"/> (a job takes no missing array).</summary>
        private NativeArray<int> _noVertex;
        private NativeArray<FracturePiece> _noFracture;
        /// <summary>
        /// The rows of cells round a grain's own, nearest first (<see cref="RowOf"/>, worked out once): reach 1's nine at
        /// [0, 9), reach 2's twenty-five at [9, 34).
        /// </summary>
        private NativeArray<int2> _rows;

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
            _groundSeen = new NativeArray<float4>(capacity, Allocator.Persistent);
            _lying = new NativeArray<float4>(capacity, Allocator.Persistent);
            _clearSeen = new NativeArray<float4>(capacity, Allocator.Persistent);
            _sorted = new NativeArray<int>(capacity, Allocator.Persistent);
            _cellOfGrain = new NativeArray<int>(capacity, Allocator.Persistent);
            _near = new NativeArray<NearGrain>(capacity + 4, Allocator.Persistent); // (read four at a time past the last)
            _hashed = new NativeArray<int>(1, Allocator.Persistent);
            _cellStart = new NativeArray<int>(TableSize + 1, Allocator.Persistent); // (and where the last cell's grains end)
            _cellCount = new NativeArray<int>(TableSize, Allocator.Persistent);
            _absorb = new NativeQueue<int>(Allocator.Persistent);
            _impacts = new NativeQueue<ParticleImpact>(Allocator.Persistent);
            _deposits = new NativeList<ParticleDeposit>(1024, Allocator.Persistent);
            _left = new NativeList<float4>(256, Allocator.Persistent);
            _trickle = new NativeQueue<ParticleDeposit>(Allocator.Persistent);
            Instances = new NativeArray<GrainInstance>(capacity, Allocator.Persistent);
            _stats = new NativeArray<long>(8, Allocator.Persistent);
            _breaks = new NativeArray<int>(1, Allocator.Persistent);
            _emit = new NativeArray<uint>(3, Allocator.Persistent);
            _noVertex = new NativeArray<int>(1, Allocator.Persistent);
            _noFracture = new NativeArray<FracturePiece>(1, Allocator.Persistent);
            _solids = new NativeArray<Solid>(VoxelGrid.MaxSolids, Allocator.Persistent);
            _rows = new NativeArray<int2>(34, Allocator.Persistent);
            for (var r = 0; r < 9; r++) _rows[r] = RowOf(r, 1);
            for (var r = 0; r < 25; r++) _rows[9 + r] = RowOf(r, 2);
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
                Wait();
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

        /// <summary>The grains (first <see cref="Count"/> entries). While a step runs (<see cref="BeginStep"/>) asking for them waits for it.</summary>
        public NativeArray<SoilParticle> Particles
        {
            get
            {
                Wait();
                return _particles;
            }
        }

        /// <summary>Render data written by the last <see cref="Step"/> (the first <see cref="Placed"/> entries).</summary>
        public NativeArray<GrainInstance> Instances { get; private set; }
        /// <summary>
        /// How many of the grains <see cref="Instances"/> tells of, from the first on. Those added since the last step are not among them: at their numbers
        /// stands what was drawn there last, a grain long gone. <c>Place(Placed)</c> tells of them too.
        /// </summary>
        public int Placed { get; private set; }
        private float _aheadWas; // (how far on those in flight were drawn last)
        /// <summary>Ground that came to rest this step (apply to the grid, then it is cleared on the next step).</summary>
        public NativeList<ParticleDeposit> Deposits => _deposits;

        public Vector3 Origin { get; set; }
        public int Substeps { get; set; } = 2;
        /// <summary>
        /// Rounds of contacts in a substep. A round after the first looks again only at the grains the one before moved by
        /// <see cref="AgainShare"/> of their radius or more — those still coming down into the heap; the rest are as good
        /// as resolved. (Two full rounds cost 0.45 ms a step more in a settling heap of 16,000 grains' worth; one round
        /// left the drawn ground under a pour stepping back and forth twice as often, up to 3.5 cm.) While solid boxes
        /// lie in the grid (<see cref="VoxelGrid.SetSolids"/>) every grain moved goes round again: clods on a moving top
        /// are carried by what they rest on as it is pushed in its turn — with fewer rounds a quarter of them slipped off
        /// a belt's end before they got there.
        /// </summary>
        public int Iterations { get; set; } = 2;
        /// <summary>
        /// How much more of a contact's correction the upper of two grains takes, per unit of the contact normal's
        /// height (its share is ½ + normal.y × this, at most all): at 1 a grain resting on another takes all of it and the
        /// pile stands like stacked balls (~60° flanks); at 0 every contact is shared evenly (before 0.3.5) and the pile
        /// slumps like sand (~32°) but its clods jostle and float over each other more; the default 0.3 gives a heap of
        /// clods ~35° flanks with few hanging. A grain going into the ground or asleep always gives way to none.
        /// </summary>
        public float StackShare { get; set; } = 0.3f;
        public float Restitution { get; set; } = 0.15f;
        /// <summary>Seconds a sleeping grain waits (random in range) before it turns back into voxels.</summary>
        public Vector2 AbsorbDelay { get; set; } = new Vector2(0.4f, 1.0f);
        /// <summary>
        /// The share of its going into the ground over which a grain hands its ground to the grid, little by little (so the
        /// surface rises under a heap smoothly). 0 = all at once, the moment it lies on the ground.
        /// </summary>
        public float GiveOver { get; set; } = 0.75f;
        /// <summary>A solid box and the world box round it that a grain must be in to touch it.</summary>
        private struct Solid
        {
            public SolidBox Box;
            public float3 Min, Max;
        }

        private NativeArray<Solid> _solids;
        private int _solidCount, _solidsVersion = -1;

        /// <summary>
        /// Takes the field's solid boxes (<see cref="VoxelGrid.SetSolids"/>) when they changed: in world space, each with the
        /// world box a grain must be in to touch it. A grain lying on one that went comes down.
        /// </summary>
        private void SyncSolids()
        {
            if (_solidsVersion == _grid.SolidsVersion) return;
            _solidsVersion = _grid.SolidsVersion;
            var origin = (float3)Origin;
            var n = _grid.SolidCount;
            for (var k = 0; k < n; k++)
            {
                var b = _grid.Solid(k);
                b.Center += origin;
                var r = new float3x3(b.Rotation);
                var extent = math.abs(r.c0) * b.Half.x + math.abs(r.c1) * b.Half.y + math.abs(r.c2) * b.Half.z + MaxRadius;
                _solids[k] = new Solid { Box = b, Min = b.Center - extent, Max = b.Center + extent };
            }

            _solidCount = n;
        }

        /// <summary>Robot capsule (bottom, top, radius) that pushes grains aside; radius 0 = none.</summary>
        public float3 CapsuleA { get; set; }
        public float3 CapsuleB { get; set; }
        public float CapsuleRadius { get; set; }
        private float4 _capsuleWas;
        /// <summary>Spray / homing grains that are drawn but carry no mass.</summary>
        public int MassCount { get; private set; }
        /// <summary>Grains lying on the ground and going into it (settling grains and crumbs that have landed).</summary>
        public int LandedCount { get; private set; }

        /// <summary>
        /// Clods lying asleep long (<see cref="HeldAfter"/>) past their time to go into the ground: held out of it — their
        /// ground has no room under a solid box lying over or beside them (<see cref="VoxelGrid.SetSolids"/>), or they lie
        /// on clods that are. They stay clods until that changes. With <see cref="Count"/> equal to it, the grains are at
        /// rest.
        /// </summary>
        public int HeldCount { get; private set; }

        /// <summary>How long past its time to go into the ground a sleeping clod has lain when it counts as held (s).</summary>
        public const float HeldAfter = 1f;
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
            Wait();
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
        /// <param name="maxLump">The biggest a lump made of its grains may be (radius, m): ground breaking out of a thin
        /// layer comes out in pieces no thicker than the layer.</param>
        public int EmitVolume(Vector3 center, Vector3 half, Vector3 velocity, float jitter, int material, int units, byte wet, byte variantMask,
            int unitsPerGrain = UnitsPerGrain, float maxLump = float.MaxValue)
        {
            if (units <= 0) return 0;
            var per = Mathf.Clamp(unitsPerGrain, 1, 255);
            var free = Capacity - Count;
            if (free <= 0) return units;
            Wait();
            var needed = (units + per - 1) / per;
            if (needed > free) per = Mathf.Min((units + free - 1) / free, 255);
            _emit[0] = (uint)Count;
            _emit[1] = _seed;
            new EmitJob
            {
                Particles = _particles, State = _emit, Center = center, Half = half, Velocity = velocity, Jitter = jitter,
                Material = material, Units = units, Per = per, Wet = wet, VariantMask = variantMask, MaxLump = maxLump,
                Capacity = Capacity, UnitVolume = _unitVolume, LumpMaxRadius = _lumpMaxRadius, AbsorbDelay = AbsorbDelay,
                Lumps = _clumps.Share > 0f && variantMask != 2 && _rigid[Mathf.Clamp(material, 0, _rigid.Length - 1)] == 0,
                Share = _clumps.Share, MinPieces = _clumps.MinPieces, MaxPieces = _clumps.MaxPieces,
            }.Run();
            Count = (int)_emit[0];
            _seed = _emit[1];
            return (int)_emit[2];
        }

        /// <summary>
        /// <see cref="EmitVolume"/>'s work, compiled: the grains laid on a jittered lattice, then lumps made of some of them,
        /// then the pool closed up behind the grains that went into lumps. (In plain C# a crumbling cell's 32 grains took
        /// 28 µs, and a seismic blast's 24 bursts of 1,500 grains 28 ms, all in one frame.)
        /// </summary>
        [BurstCompile]
        private struct EmitJob : IJob
        {
            public NativeArray<SoilParticle> Particles;
            /// <summary>[0] the number of grains (in and out), [1] the seed (in and out), [2] the units that did not fit (out).</summary>
            public NativeArray<uint> State;
            public float3 Center, Half, Velocity;
            public float Jitter, MaxLump, UnitVolume, LumpMaxRadius;
            public float2 AbsorbDelay;
            public int Material, Units, Per, Capacity;
            public byte Wet, VariantMask;
            /// <summary>Whether some of the grains go into lumps, and how (<see cref="ClumpSettings"/>).</summary>
            public bool Lumps;
            public float Share;
            public int MinPieces, MaxPieces;

            private uint _seed;
            private int _count;

            /// <summary>As <see cref="GranularSolver.Next"/>.</summary>
            private uint Next()
            {
                _seed = _seed * 1664525u + 1013904223u;
                return math.hash(new uint2(_seed, (uint)_count));
            }

            private float RadiusFor(int units) => math.min(MaxRadius, math.pow(units * UnitVolume * Packing * 3f / (4f * math.PI), 1f / 3f));

            private float LumpRadiusFor(int units) => math.min(LumpMaxRadius, math.pow(units * UnitVolume * Packing * 3f / (4f * math.PI), 1f / 3f));

            public void Execute()
            {
                _count = (int)State[0];
                _seed = State[1];
                var units = Units;
                var per = Per;
                var r = new Unity.Mathematics.Random(Next() | 1u);
                // Jittered lattice, never overlapping: overlapping spawns would be pushed apart violently (a heap "explodes").
                var count = (units + per - 1) / per;
                var radius = RadiusFor(per);
                var spacing = radius * 2.05f;
                var size = math.max(Half * 2f, spacing);
                var cells = math.max(new int3(1), (int3)math.floor(size / spacing));
                while (cells.x * cells.y * cells.z < count)
                {
                    // Not enough room in the box: grow it upward (a falling column), then sideways.
                    if (cells.y <= cells.x) cells.y++;
                    else { cells.x++; cells.z++; }
                }

                var lattice = cells.x * cells.y * cells.z;
                var stride = math.max(1, lattice / count);
                var origin = new float3(Center.x - (cells.x - 1) * spacing * 0.5f, Center.y - math.max(Half.y - radius, 0f),
                    Center.z - (cells.z - 1) * spacing * 0.5f);
                var slot = (int)(r.NextUInt() % (uint)stride);
                var firstSlot = slot;
                var first = _count;
                while (units > 0 && _count < Capacity)
                {
                    var u = math.min(per, units);
                    units -= u;
                    var k = slot % lattice;
                    slot += stride;
                    var cell = new int3(k % cells.x, k / (cells.x * cells.z), (k / cells.x) % cells.z);
                    var jitter3 = r.NextFloat3(-0.02f, 0.02f) * spacing;
                    var p = origin + (float3)cell * spacing + jitter3;
                    var v = Velocity + r.NextFloat3Direction() * (Jitter * r.NextFloat());
                    var variant = VariantMask == 2 ? (byte)2 : (byte)(r.NextFloat() < 0.3f ? 1 : 0);
                    Add(p, v, RadiusFor(u) * r.NextFloat(0.88f, 1f), u, variant);
                }

                if (Lumps) LumpNeighbours(first, _count - first, cells, firstSlot, stride, ref r);
                State[0] = (uint)_count;
                State[1] = _seed;
                State[2] = (uint)units;
            }

            /// <summary>As <see cref="GranularSolver.Add"/>, for a grain of loose ground.</summary>
            private void Add(float3 position, float3 velocity, float radius, int units, byte variant)
            {
                if (_count >= Capacity) return;
                var h = Next();
                var r = new Unity.Mathematics.Random(h | 1u);
                Particles[_count] = new SoilParticle
                {
                    Position = position,
                    Previous = position,
                    Velocity = velocity,
                    Rotation = r.NextQuaternionRotation(),
                    Spin = r.NextFloat3Direction() * r.NextFloat(2f, 10f),
                    Radius = radius,
                    Life = 12f,
                    AbsorbAt = math.lerp(AbsorbDelay.x, AbsorbDelay.y, r.NextFloat()),
                    Units = (ushort)math.clamp(units, 0, ushort.MaxValue),
                    Material = (byte)math.clamp(Material, 0, 255),
                    Kind = Mass,
                    Wet = Wet,
                    Variant = variant,
                    Seed = (byte)(h >> 24),
                };
                _count++;
            }

            /// <summary>
            /// Makes lumps of some of the grains [first, first + count): a random grain and grains that touch it — a random
            /// number of them — become one lump in their middle, carrying all their ground, until
            /// <see cref="ClumpSettings.Share"/> of the grains have gone into lumps.
            /// <para>The grains lie on the lattice <see cref="Execute"/> laid them on (<paramref name="cells"/>; grain i at
            /// slot <paramref name="firstSlot"/> + i · <paramref name="stride"/>), each jittered by at most 2 % of its spacing:
            /// two touch (are within 1.25 spacings) exactly when their slots are next to each other along an axis — a diagonal
            /// neighbour is 1.36 spacings off at the least. So the grains that touch a lump's piece are found among its six
            /// neighbouring slots, taken in the order of the pool. (Each piece looked through every grain of the burst, and
            /// through the lump for each of them: a seismic blast's 24 bursts of ~1,500 grains took a third of a second to form
            /// their lumps.)</para>
            /// </summary>
            private unsafe void LumpNeighbours(int first, int count, int3 cells, int firstSlot, int stride, ref Unity.Mathematics.Random r)
            {
                if (count < 2) return;
                var want = (int)math.round(count * math.saturate(Share));
                var min = math.max(2, MinPieces);
                var max = math.clamp(MaxPieces, min, 64);
                var lattice = cells.x * cells.y * cells.z;
                var grainAt = new NativeArray<int>(lattice, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                for (var k = 0; k < lattice; k++) grainAt[k] = -1;
                for (var i = 0; i < count; i++) grainAt[(firstSlot + i * stride) % lattice] = first + i;
                var members = stackalloc int[64];
                var near = stackalloc int[6];
                var lumped = 0;
                for (var tries = 0; tries < count && lumped + min <= want; tries++)
                {
                    var seed = first + r.NextInt(count);
                    if (Particles[seed].Pieces != 0 || Particles[seed].Dead != 0) continue;
                    var size = math.min(r.NextInt(min, max + 1), want - lumped);
                    if (size < 2) break;
                    var length = 0;
                    members[length++] = seed;
                    // Grown through touching grains: each new piece touches one already in the lump.
                    for (var m = 0; m < length && length < size; m++)
                    {
                        // Its neighbours on the lattice, in the pool's order.
                        var slot = (firstSlot + (members[m] - first) * stride) % lattice;
                        int x = slot % cells.x, y = slot / (cells.x * cells.z), z = slot / cells.x % cells.z;
                        var found = 0;
                        for (var d = 0; d < 6; d++)
                        {
                            int nx = x, ny = y, nz = z;
                            if (d == 0) nx--; else if (d == 1) nx++; else if (d == 2) ny--; else if (d == 3) ny++; else if (d == 4) nz--; else nz++;
                            if (nx < 0 || ny < 0 || nz < 0 || nx >= cells.x || ny >= cells.y || nz >= cells.z) continue;
                            var j = grainAt[nx + cells.x * (nz + cells.z * ny)];
                            if (j < 0) continue;
                            var at = found++;
                            for (; at > 0 && near[at - 1] > j; at--) near[at] = near[at - 1];
                            near[at] = j;
                        }

                        for (var c = 0; c < found && length < size; c++)
                        {
                            var j = near[c];
                            var q = Particles[j];
                            if (q.Pieces != 0 || q.Dead != 0) continue;
                            var taken = false;
                            var grown = 0;
                            for (var k = 0; k < length; k++)
                            {
                                taken |= members[k] == j;
                                grown += Particles[members[k]].Units;
                            }

                            if (taken) continue;
                            if (LumpRadiusFor(grown + q.Units) > MaxLump) break; // as big as it may be
                            members[length++] = j;
                        }
                    }

                    if (length < 2) continue;
                    // One lump in their middle, with all their ground and their mean speed; the others are gone.
                    var lump = Particles[members[0]];
                    var middle = float3.zero;
                    var speed = float3.zero;
                    var units = 0;
                    for (var k = 0; k < length; k++)
                    {
                        var q = Particles[members[k]];
                        middle += q.Position;
                        speed += q.Velocity;
                        units += q.Units;
                        if (k == 0) continue;
                        q.Dead = 1;
                        Particles[members[k]] = q;
                    }

                    lump.Position = lump.Previous = middle / length;
                    lump.Velocity = speed / length;
                    lump.Units = (ushort)math.min(units, ushort.MaxValue);
                    lump.Pieces = (byte)length;
                    lump.Radius = LumpRadiusFor(units) * r.NextFloat(0.92f, 1f);
                    if (lump.Radius > MaxRadius) lump.Flags |= FlagNoContacts;
                    Particles[members[0]] = lump;
                    lumped += length;
                }

                grainAt.Dispose();
                // The grains that went into lumps leave the pool at once (they are the last in it: the rest keep their order).
                var n = first;
                for (var i = first; i < first + count; i++)
                {
                    if (Particles[i].Dead != 0) continue;
                    if (n != i) Particles[n] = Particles[i];
                    n++;
                }

                _count = n;
            }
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
            Wait();
            new WakeBoxJob { Particles = _particles, Min = min, Max = max }.Run(Count);
        }

        /// <summary>
        /// Wakes sleeping grains whose own cell or supporting cell (below) is in <paramref name="cells"/> — the voxels under
        /// them changed (soil slid, compacted, a cell was dug). Grains elsewhere sleep on.
        /// </summary>
        public void WakeCells(NativeList<int> cells)
        {
            if (Count == 0 || cells.Length == 0) return;
            Wait();
            var set = new NativeParallelHashSet<int>(cells.Length * 2, Allocator.TempJob);
            for (var k = 0; k < cells.Length; k++) set.Add(cells[k]);
            new WakeCellsJob
            {
                Particles = _particles, Cells = set, Origin = Origin, VoxelSize = _grid.VoxelSize,
                SizeX = _grid.SizeX, SizeY = _grid.SizeY, SizeZ = _grid.SizeZ,
            }.Schedule(Count, 256).Complete();
            set.Dispose();
        }

        /// <summary>
        /// Marks the cells under the grains lying on the ground — those asleep, hardly moving, or going into the ground — in
        /// <paramref name="cells"/>: the cell at the foot of each, and those its footprint reaches (density samples, as
        /// <see cref="SoilSimulation"/> counts them). Returns whether any grain lies anywhere.
        /// </summary>
        private float _substep;
        private int _substeps = 1;

        /// <summary>The bits of <see cref="SoilParticle.Variant"/> that hold the shape class; the piece is over them.</summary>
        public const int ClassBits = 2, ClassMask = (1 << ClassBits) - 1;

        private NativeArray<FracturePiece> _fracture;
        private int _fractureClasses, _fractureShapes, _fractureNodes;

        /// <summary>
        /// How the host's lump shapes come apart. For every shape class with its bit in <paramref name="classes"/>, and each
        /// of the <paramref name="shapes"/> shapes of a class (the host draws shape Seed % shapes), a tree of
        /// <paramref name="nodes"/> pieces in heap order — 0 the whole, 2k + 1 and 2k + 2 the two pieces k breaks into —
        /// at <c>pieces[(class * shapes + shape) * nodes + node]</c>. A lump of such a shape that breaks comes apart into
        /// its own pieces, each where it lay in the lump, turned as the lump was and drawn as that piece (its node in
        /// <see cref="SoilParticle.Variant"/>, over the class bits); a piece that breaks again comes apart into its own
        /// two, and so on to the tree's bottom. Without it (or past the bottom) a lump breaks into grains of their own
        /// shapes round its middle. (So it broke always: the lump went and grains of new shapes and sizes stood round where
        /// it had been — it did not look broken, it looked swapped.)
        /// </summary>
        public void SetFracture(FracturePiece[] pieces, int classes, int shapes, int nodes)
        {
            Wait();
            if (_fracture.IsCreated) _fracture.Dispose();
            _fracture = new NativeArray<FracturePiece>(pieces, Allocator.Persistent);
            _fractureClasses = classes;
            _fractureShapes = math.max(1, shapes);
            _fractureNodes = math.max(1, nodes);
        }

        internal bool MarkLying(CellSet cells)
        {
            if (Count == 0) return false;
            Wait();
            var any = new NativeArray<int>(1, Allocator.TempJob);
            new MarkLyingJob
            {
                Particles = _particles, Count = Count, Cells = cells, Any = any, Origin = Origin, Inverse = 1f / _grid.VoxelSize,
                Size = new int3(_grid.SizeX, _grid.SizeY, _grid.SizeZ),
                Still = NearGrain.StillSpeed * math.max(_substep, 1e-4f), // how far one lying still moves in a substep
            }.Run();
            var result = any[0] != 0;
            any.Dispose();
            return result;
        }

        /// <summary>
        /// <see cref="MarkLying"/>'s work: every grain that lies still (or goes into the ground) marks the cells under its foot
        /// and its footprint. (A loop of plain C# over every grain, run by every soil tick — after a big blast a sixth of a
        /// frame in the editor.)
        /// </summary>
        [BurstCompile]
        private unsafe struct MarkLyingJob : IJob
        {
            [ReadOnly] public NativeArray<SoilParticle> Particles;
            public int Count;
            public CellSet Cells;
            public NativeArray<int> Any;
            public float3 Origin;
            public float Inverse;
            public int3 Size;
            public float Still;

            public void Execute()
            {
                var grains = (SoilParticle*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Particles);
                var any = false;
                for (var i = 0; i < Count; i++)
                {
                    ref readonly var p = ref grains[i];
                    if (p.Dead != 0) continue;
                    var foot = p.Position;
                    var r = p.Radius;
                    if (p.Kind == Settle) foot = p.DrawnTo;
                    else if (p.Kind != Mass || ((p.Flags & FlagAsleep) == 0 && math.lengthsq(p.Position - p.Previous) > Still * Still)) continue;
                    else foot.y -= r;
                    // The foot and its footprint (a grain wider than it is tall lies on more than one sample).
                    for (var k = 0; k < 5; k++)
                    {
                        var at = foot + (k == 0 ? float3.zero : new float3(k == 1 ? r : k == 2 ? -r : 0f, 0f, k == 3 ? r : k == 4 ? -r : 0f) * 0.7f);
                        var c = (int3)math.round((at - Origin) * Inverse);
                        if (math.any(c < 0) || math.any(c >= Size)) continue;
                        Cells.Add((c.y * Size.z + c.z) * Size.x + c.x);
                        any = true;
                    }
                }

                Any[0] = any ? 1 : 0;
            }
        }

        /// <summary>Lands every mass grain now (before a save, or to make room). Deposits go to <see cref="Deposits"/>.</summary>
        public void AbsorbAll()
        {
            if (Stepping) EndStep(); // (what came to rest in it is handed over with the rest)
            else _deposits.Clear();
            for (var i = 0; i < Count; i++)
            {
                var p = _particles[i];
                if ((p.Kind == Mass || p.Kind == Settle) && p.Units > 0)
                    _deposits.Add(new ParticleDeposit { Cell = DropCell(p.Position), Material = p.Material, Units = p.Units, Coated = (p.Flags & FlagCoated) != 0 });
            }

            Count = 0;
            Placed = 0;
            MassCount = 0;
            UnitsInFlight = 0;
        }

        /// <summary>Absorbs every resting grain inside a world sphere into <see cref="Deposits"/> (the scoop takes them too).</summary>
        public void AbsorbWithin(Vector3 center, float radius)
        {
            EndStep(); // (it tells grains by their places in the list, which this closes up)
            var before = Count;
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
            // (Those left have other numbers now. Not told of it, the renderer drew the ones taken for a frame more, and left out as many of the others: at every
            // scoop beside a heap some of its clods blinked.)
            if (Count != before) Place(0, _aheadWas);
        }

        /// <summary>
        /// The grains lying inside a world sphere give all their ground at once, into <see cref="Deposits"/>, as <see cref="AbsorbWithin"/> has them do — but
        /// they are seen going: empty from now on, each goes into the ground where it lies, or falls and goes into it there, as any other that has come to
        /// rest. (A scoop takes what lies where it bites. Gone within one frame, a dozen clods before the digger blinked out at every stroke.) What flies
        /// through the sphere (<see cref="FliesOn"/>) is no part of the ground there: it keeps its own and flies on.
        /// </summary>
        public void SettleWithin(Vector3 center, float radius)
        {
            EndStep();
            var before = Count;
            var r2 = radius * radius;
            for (var i = 0; i < Count; i++)
            {
                var p = _particles[i];
                if ((p.Kind != Mass && p.Kind != Settle) || p.Dead != 0 || math.distancesq(p.Position, center) > r2) continue;
                if (p.Kind == Mass && (p.Flags & FlagAsleep) == 0 && math.lengthsq(p.Velocity) > FliesOn * FliesOn) continue;
                if (p.Units > 0) _deposits.Add(new ParticleDeposit { Cell = DropCell(p.Position), Material = p.Material, Units = p.Units, Coated = (p.Flags & FlagCoated) != 0 });
                p.Units = 0;
                if (Count >= _particles.Length - SettleReserve) p.Dead = 2;
                else if (p.Kind == Mass)
                {
                    // It falls straight down from where it is seen: one that rolls is a step ahead of that, one that comes out of the ground is still in it.
                    p.Position += InGroundStill(p, _aheadWas) + Moved(p, _aheadWas, _substep > 0f ? 1f / _substep : 0f, _substeps - 1) * new float3(1f, 0f, 1f);
                    Leave(ref p);
                }
                else p.Slept = 0f;
                _particles[i] = p;
            }

            Compact();
            if (Count != before) Place(0, _aheadWas);
        }

        /// <summary>A grain faster than this (m/s) does not lie where it is.</summary>
        private const float FliesOn = 2.5f;

        /// <summary>
        /// From here on a grain takes no part in the pile: it goes into the ground. It still holds its ground and hands it over little by little while it goes
        /// flat (so the surface rises smoothly under it, not in one jump as a whole layer of the heap hands over at once) — once it lies on the ground: until
        /// then it falls (it may have been resting on grains that are gone, or in flight).
        /// </summary>
        private static void Leave(ref SoilParticle p)
        {
            p.Kind = Settle;
            p.Pieces = 0;
            p.AbsorbAt = math.max(p.Flat - 1f, 0f);
            p.Flat = 0f;
            p.Slept = p.Units; // what it had to give (Units counts down)
            p.Age = 0f;
            p.Life = FallSeconds;
            p.Velocity = new float3(0f, (p.Flags & FlagAsleep) != 0 ? 0f : math.min(p.Velocity.y, 0f), 0f);
            p.Rest = 0f;
            p.Blow = 0f;
            p.Flags &= FlagCoated;
        }

        /// <summary>
        /// Coats the grains and lumps touching a sphere (<see cref="FlagCoated"/>): glue or paint sprayed on them. Returns
        /// how many were newly coated.
        /// </summary>
        public int Coat(Vector3 center, float radius)
        {
            Wait();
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
        /// A step that was begun is ended first: give its <see cref="Deposits"/> to the grid before the grid is saved.
        /// </summary>
        public unsafe byte[] Capture()
        {
            EndStep();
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
                if (!fine)
                {
                    grains.Dispose();
                    return false;
                }

                // (A state of a version before 0.4.2 does not say where a crumb that goes into the ground is drawn: where it lies.)
                if (g.Kind != Spray || (g.Flags & FlagLanded) == 0 || math.lengthsq(g.DrawnNormal) > 0.5f) continue;
                g.DrawnNormal = FaceUp(math.normalizesafe(g.Normal, new float3(0, 1, 0)));
                g.DrawnTo = (g.Flags & FlagHasTo) != 0 ? g.To : g.Position - g.DrawnNormal * g.Radius;
                grains[i] = g;
            }

            Wait();
            _begun = 0f; // (a step of the grains that are dropped)
            NativeArray<SoilParticle>.Copy(grains, _particles, count);
            grains.Dispose();
            Count = count;
            _seed = seed;
            _deposits.Clear();
            while (_absorb.TryDequeue(out _)) { }
            while (_trickle.TryDequeue(out _)) { }
            while (_impacts.TryDequeue(out _)) { }
            Compact(); // (counts the grains and the lumps; nothing is dead in a saved state)
            Placed = 0; // (what the renderer was told of are the grains that were dropped)
            return true;
        }

        // ------------------------------------------------------------------ stepping

        /// <summary>Grains that hit the ground hard, for the host to take out (dust, sounds). While a step runs asking for them waits for it.</summary>
        public NativeQueue<ParticleImpact> Impacts
        {
            get
            {
                Wait();
                return _impacts;
            }
        }

        /// <summary>Advances <paramref name="dt"/> seconds. Fills <see cref="Deposits"/>, <see cref="Impacts"/>, <see cref="Instances"/>.</summary>
        public void Step(float dt, float3 homingTarget, bool hasHomingTarget)
        {
            BeginStep(dt, homingTarget, hasHomingTarget);
            EndStep();
        }

        private JobHandle _running;
        private float _begun;

        /// <summary>Whether a step has been begun (<see cref="BeginStep"/>) and not ended.</summary>
        public bool Stepping => _begun > 0f;

        /// <summary>
        /// The first half of a <see cref="Step"/>: the grains start to move on the worker threads, and this returns at once. A host that begins the next
        /// step when its frame's work is done, and ends it (<see cref="EndStep"/>) at the start of the next frame, has the workers do it while the frame is
        /// drawn: of the milliseconds a big blast's grains take, a few tenths are left to the main thread.
        /// <para>Till then the workers read the ground: before the grid is written (dug, poured on, meshed, a tick of <see cref="SoilSimulation"/>) call
        /// <see cref="Wait"/>. What is asked of this solver waits by itself, and grains added meanwhile move from the next step on.</para>
        /// </summary>
        public void BeginStep(float dt, float3 homingTarget, bool hasHomingTarget)
        {
            if (Stepping) EndStep(); // (one nobody ended: what came to rest in it is handed over with this one's)
            else _deposits.Clear();
            SyncSolids();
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
            var before = _substep * _substeps; // (the last step's seconds)
            _substep = h;
            _substeps = substeps;
            var field = Field();
            // (How the capsule moved since the last step, a substep's share: one put somewhere new — the robot teleported,
            // or just come — moved not at all.)
            var capsuleMove = _capsuleWas.w > 0f && CapsuleRadius > 0f && math.distancesq(CapsuleA, _capsuleWas.xyz) < 4f
                ? (CapsuleA - _capsuleWas.xyz) / substeps : float3.zero;
            _capsuleWas = new float4(CapsuleA, CapsuleRadius > 0f ? 1f : 0f);
            var capsule = new Capsule { A = CapsuleA, B = CapsuleB, Radius = CapsuleRadius, Move = capsuleMove };

            _breaks[0] = 0;
            var handle = default(JobHandle);
            for (var s = 0; s < substeps; s++)
            {
                var last = s == substeps - 1;
                // (The hash's counts are cleared as the grains move: nothing reads them until they are counted anew.)
                var clearing = new ClearCountsJob { CellCount = _cellCount }.Schedule(TableSize / ClearCountsJob.Part, 1, handle);
                handle = new PredictJob
                {
                    Particles = _particles, Field = field, Friction = _friction, BreakSpeed = _breakSpeed, Dt = h, Restitution = Restitution, GroundSeen = _groundSeen,
                    HomingTarget = homingTarget, HasHomingTarget = hasHomingTarget, Impacts = _impacts.AsParallelWriter(),
                    Trickle = _trickle.AsParallelWriter(), Last = last, GiveOver = GiveOver, First = s == 0, Lying = _lying, ClearSeen = _clearSeen,
                    CellOfGrain = _cellOfGrain, Breaks = _breaks,
                }.Schedule(Count, LookBatch, handle);
                handle = JobHandle.CombineDependencies(handle, clearing);
                handle = new HashJob { CellOfGrain = _cellOfGrain, Count = Count, CellStart = _cellStart, CellCount = _cellCount, Sorted = _sorted, Hashed = _hashed }.Schedule(handle);
                for (var it = 0; it < math.max(1, Iterations); it++)
                {
                    // (What its neighbours read of each grain: taken in parallel — the sort itself is one thread's.)
                    handle = new NearAgainJob { Particles = _particles, Sorted = _sorted, Hashed = _hashed, Near = _near, Dt = h }.Schedule(Count, 256, handle);
                    handle = new ContactJob
                    {
                        Particles = _particles, Delta = _delta, Stab = _stab, Wake = _wake, Hit = _hit, CellStart = _cellStart,
                        Sorted = _sorted, Near = _near, Friction = _friction, BreakSpeed = _breakSpeed, Dt = h, Stack = StackShare, Rows = _rows,
                        Again = it > 0, AgainMin = _solidCount > 0 ? 0f : AgainShare,
                    }.Schedule(Count, 32, handle);
                    handle = new ApplyJob { Particles = _particles, Delta = _delta, Stab = _stab, Hit = _hit, Breaks = _breaks }.Schedule(Count, 256, handle);
                }

                handle = new FinishJob
                {
                    Particles = _particles, Wake = _wake, Field = field, Friction = _friction, Capsule = capsule, Dt = h, StepDt = dt, BeforeDt = before,
                    GroundSeen = _groundSeen, ClearSeen = _clearSeen,
                    Absorb = _absorb.AsParallelWriter(), Last = last, Solids = _solids, SolidCount = _solidCount,
                    CellStart = _cellStart, Sorted = _sorted, Near = _near, Rows = _rows, Breaks = _breaks,
                }.Schedule(Count, LookBatch, handle);
            }

            _running = handle;
            _begun = dt;
            JobHandle.ScheduleBatchedJobs();
        }

        /// <summary>
        /// Waits until the workers are done with the step that was begun: from then on the grid may be written. The step still has to be ended
        /// (<see cref="EndStep"/>). Costs nothing when none is running.
        /// </summary>
        public void Wait()
        {
            if (_begun > 0f) _running.Complete();
        }

        /// <summary>
        /// The other half of a step that was begun: what came to rest goes into the ground, lumps that took a blow break, the grains are counted and told
        /// to the renderer. Fills <see cref="Deposits"/> and <see cref="Instances"/>. Nothing when none was begun.
        /// </summary>
        /// <param name="ahead">Where grains in flight are drawn: as many seconds on from where the step has brought them, or back, less than 0. A step is
        /// begun before its frame's length is known: with the difference given here they move as evenly as in a <see cref="Step"/>. Back they are drawn on the
        /// way they really went. On, by their speed — no farther than the ground is from them, but it knows nothing of what else they are about to hit: so
        /// have a step reach a little too far (as far as the longest of the last frames was long) rather than fall short.</param>
        public void EndStep(float ahead = 0f)
        {
            if (!Stepping) return;
            Wait();
            _begun = 0f;

            // Ground handed over this step by the grains going into the ground (a little each, see PredictJob).
            if (!_trickle.IsEmpty()) new DrainJob { Queue = _trickle, Into = _deposits }.Run();

            // Grains that slept long enough go back into the grid (bottom-up: lowest first, so the pile's surface stays grains).
            // The ground goes to the surface under the grain (never into a cell hanging in the air).
            _left.Clear();
            while (_absorb.TryDequeue(out var i))
            {
                var p = _particles[i];
                if (p.Dead != 0 || p.Kind != Mass) continue;
                if (Count < _particles.Length - SettleReserve)
                {
                    // (What lies on it stays asleep: it is carried down as this one goes — see FinishJob.RestOn.)
                    p.Velocity = float3.zero;
                    Leave(ref p);
                }
                else
                {
                    // The pool is nearly full: new ground in flight matters more than the farewell.
                    _deposits.Add(new ParticleDeposit { Cell = DropCell(p.Position), Material = p.Material, Units = p.Units, Coated = (p.Flags & FlagCoated) != 0 });
                    p.Dead = 2;
                    _left.Add(new float4(p.Position, p.Radius));
                }

                _particles[i] = p;
            }

            // What lay on a grain that is gone at once has nothing under it any more: it wakes and comes down.
            if (_left.Length > 0)
                new WakeOnJob { Particles = _particles, Left = _left, CellStart = _cellStart, CellCount = _cellCount, Sorted = _sorted }.Run();
            // Lumps that took a blow break into smaller ones — as far as there is room for the pieces.
            if (_breaks[0] != 0)
            {
                _stats[6] = Count;
                new BreakJob
                {
                    Particles = _particles, Stats = _stats, Capacity = _particles.Length - SettleReserve, BreakSpeed = _breakSpeed,
                    UnitVolume = _unitVolume, LumpMaxRadius = _lumpMaxRadius, AbsorbDelay = AbsorbDelay, Packing = Packing,
                    Fracture = _fracture.IsCreated ? _fracture : _noFracture, FractureClasses = _fracture.IsCreated ? _fractureClasses : 0,
                    FractureShapes = _fractureShapes, FractureNodes = _fractureNodes,
                }.Run();
                Count = (int)_stats[6];
            }

            Compact();
            Place(0, ahead);
        }

        /// <summary>
        /// Tells the renderer where the grains from number <paramref name="from"/> on are now (<see cref="Instances"/>): the ones added since the last
        /// step, which it would know of only after their first. Or all of them once more, those in flight drawn <paramref name="ahead"/> seconds on
        /// (see <see cref="EndStep"/>).
        /// </summary>
        public void Place(int from = 0, float ahead = 0f)
        {
            Wait();
            from = math.max(from, 0);
            if (from == 0) _aheadWas = ahead;
            if (from <= Placed) Placed = Count;
            if (from >= Count) return;
            var job = new InstanceJob
            {
                Particles = _particles, Instances = Instances, From = from, Ahead = ahead, PerSecond = _substep > 0f ? 1f / _substep : 0f,
                Earlier = _substeps - 1,
            };
            if (Count - from > 768) job.Schedule(Count - from, 128).Complete(); // (small shares: those that go into the ground, side by side, take thrice as long)
            else job.Run(Count - from); // (sooner done than handed out)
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
                Vertex = g.IsDrawn ? g.NativeVertex : _noVertex,
                Drawn = g.IsDrawn,
                BoundsAt = g.IsDrawn && g.NativeVertex.Length > g.Length ? g.Length : 0,
                BlocksX = VoxelGrid.VertexBlocks(g.SizeX),
                BlocksZ = VoxelGrid.VertexBlocks(g.SizeZ),
                Ceiling = g.NativeCeiling,
                HasCeiling = g.HasCeiling,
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
        internal const float MeshRadius = 0.45f;

        /// <summary>
        /// How far above the ground a point is (m): straight down to the surface the grains collide with (the one that is
        /// drawn). 0 = in the ground; <paramref name="max"/> = nothing that near.
        /// </summary>
        public float HeightAboveGround(Vector3 world, float max = 8f)
        {
            var field = Field();
            var v = field.ToVoxel(world);
            if (field.SampleDrawn(v) >= VoxelGrid.Iso) return 0f;
            const float coarse = 0.1f;
            var prev = 0f;
            for (var h = coarse; h <= max + coarse; h += coarse)
            {
                if (field.SampleDrawn(v - new float3(0, h / field.VoxelSize, 0)) < VoxelGrid.Iso)
                {
                    prev = h;
                    continue;
                }

                float lo = prev, hi = h; // the surface lies between: halve down to a millimetre
                for (var k = 0; k < 8; k++)
                {
                    var mid = (lo + hi) * 0.5f;
                    if (field.SampleDrawn(v - new float3(0, mid / field.VoxelSize, 0)) < VoxelGrid.Iso) lo = mid;
                    else hi = mid;
                }

                return math.min(hi, max);
            }

            return max;
        }

        /// <summary>
        /// The height of the ground the grains lie on (as it is drawn, see <see cref="VoxelGrid.NativeVertex"/>) under each
        /// of the first <paramref name="count"/> <paramref name="points"/>, looked for at most <paramref name="max"/> m
        /// down; for a point inside the ground, the surface over it (at most <paramref name="max"/> m up). NaN where there
        /// is none that near.
        /// </summary>
        public void GroundBelow(NativeArray<float3> points, NativeArray<float> heights, int count, float max = 3f)
        {
            if (count <= 0) return;
            new GroundBelowJob { Field = Field(), Points = points, Heights = heights, Max = max }.Schedule(count, 64).Complete();
        }

        [BurstCompile]
        private struct GroundBelowJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<float3> Points;
            [WriteOnly] public NativeArray<float> Heights;
            public DensityField Field;
            public float Max;

            public void Execute(int i)
            {
                var world = Points[i];
                var v = Field.ToVoxel(world);
                var step = new float3(0, 0.1f / Field.VoxelSize, 0);
                var inside = Field.SampleDrawn(v) >= VoxelGrid.Iso;
                // March down to the ground (up out of it, from inside) in 10 cm steps, then halve to a millimetre.
                var n = (int)math.ceil(Max / 0.1f);
                var dir = inside ? 1f : -1f;
                for (var k = 1; k <= n; k++)
                {
                    var at = v + step * (k * dir);
                    if (Field.SampleDrawn(at) >= VoxelGrid.Iso == inside) continue;
                    float lo = (k - 1) * 0.1f, hi = k * 0.1f; // the surface lies between (distances from the point)
                    for (var b = 0; b < 8; b++)
                    {
                        var mid = (lo + hi) * 0.5f;
                        if (Field.SampleDrawn(v + new float3(0, mid * dir / Field.VoxelSize, 0)) >= VoxelGrid.Iso == inside) lo = mid;
                        else hi = mid;
                    }

                    Heights[i] = world.y + dir * (lo + hi) * 0.5f;
                    return;
                }

                Heights[i] = float.NaN;
            }
        }

        /// <summary>Whether a point is inside the ground the grains collide with (as it is drawn).</summary>
        public bool InGround(Vector3 world)
        {
            var field = Field();
            return field.SampleDrawn(field.ToVoxel(world)) >= VoxelGrid.Iso;
        }

        /// <summary>
        /// The surface of the ground as it is drawn nearest a point: the signed distance to it (m; + out of the ground, − in
        /// it), its nearest point and its outward normal — the way out for a thing a little in the ground. False where no
        /// face is drawn within a cell or so of the point (in the air, or deep in the ground: <see cref="InGround"/> tells
        /// which). The faces are rebuilt from <see cref="VoxelGrid.NativeVertex"/>, kept to 6 mm at half-metre cells.
        /// </summary>
        public bool NearestSurface(Vector3 world, out float distance, out Vector3 point, out Vector3 normal)
        {
            var field = Field();
            var found = field.Surface(field.ToVoxel(world), out var d, out var nearest, out var n);
            distance = d * field.VoxelSize;
            point = field.Origin + nearest * field.VoxelSize;
            normal = n;
            return found;
        }

        /// <summary>
        /// <see cref="NearestSurface"/> for many points at once, in one Burst job: for each point, in
        /// <paramref name="surfaces"/> the signed distance (x, m — NaN where no face is drawn within a cell or so) and the
        /// outward normal (yzw), in <paramref name="nearest"/> the nearest point. (A few microseconds for all the things a
        /// game keeps out of the ground every physics step, where one at a time in managed code costs ten each.)
        /// </summary>
        public void NearestSurfaces(NativeArray<float3> points, NativeArray<float4> surfaces, NativeArray<float3> nearest, int count)
        {
            if (count <= 0) return;
            new NearestSurfaceJob { Field = Field(), Points = points, Surfaces = surfaces, Nearest = nearest }.Run(count);
        }

        [BurstCompile]
        private struct NearestSurfaceJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<float3> Points;
            [WriteOnly] public NativeArray<float4> Surfaces;
            [WriteOnly] public NativeArray<float3> Nearest;
            public DensityField Field;

            public void Execute(int i)
            {
                var found = Field.Surface(Field.ToVoxel(Points[i]), out var d, out var p, out var n);
                Surfaces[i] = found ? new float4(d * Field.VoxelSize, n) : new float4(float.NaN, 0f, 1f, 0f);
                Nearest[i] = found ? Field.Origin + p * Field.VoxelSize : Points[i];
            }
        }

        /// <summary>Grain <paramref name="i"/> is on its way out: being drawn away rather than lying or flying as ground.</summary>
        public bool IsLeaving(int i)
        {
            Wait();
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
            if (field.SampleDrawn(v) >= VoxelGrid.Iso) return 0f;
            const float step = 0.02f;
            for (var r = step; r <= max; r += step)
            {
                for (var k = 0; k < Directions.Length; k++)
                {
                    var d = Directions[k];
                    if (field.SampleDrawn(v + d * (r / field.VoxelSize)) < VoxelGrid.Iso) continue;
                    float lo = r - step, hi = r; // between the last sphere and this one: halve down to a millimetre
                    for (var b = 0; b < 5; b++)
                    {
                        var mid = (lo + hi) * 0.5f;
                        if (field.SampleDrawn(v + d * (mid / field.VoxelSize)) < VoxelGrid.Iso) lo = mid;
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

        /// <summary>
        /// A grain going into the ground holds up what lies on it as what is left of it: a ball as thick as it is drawn
        /// (<see cref="GrainInstance.Thickness"/>), on the ground it is drawn on. It goes flat from the top down, and what
        /// lies on it comes down with it onto the ground rising under it — no hole opens over it for them to drop into.
        /// </summary>
        private static float SettlingRadius(in SoilParticle p) => p.Radius * GrainInstance.Thickness(Melted(GoneFlat(p)));

        private static float3 SettlingCentre(in SoilParticle p, float radius) =>
            p.DrawnTo + math.normalizesafe(p.DrawnNormal, new float3(0, 1, 0)) * (radius * SettleBed);

        /// <summary>
        /// Where a grain going into the ground is for the grains touching it and lying on it: where it is drawn. It comes
        /// down from where it lay onto the ground in <see cref="DropSeconds"/> (as <see cref="Draw"/> draws it), then lies
        /// bedded in it as it goes flat. (Taken at once for bedded, it dropped what lay on it by a tenth of its size in a
        /// jerk, under the grain that was still drawn where it had been.)
        /// </summary>
        private static float3 SettlingContact(in SoilParticle p, float radius)
        {
            var bed = SettlingCentre(p, radius);
            bed.y = math.min(bed.y, p.Position.y); // (it comes down onto the ground: never up)
            var down = math.saturate(GoneFlat(p) / DropSeconds);
            return math.lerp(p.Position, bed, down * down);
        }

        /// <summary>A grain the others touch: a grain lying as ground, or one going into it that has come to lie.</summary>
        private static bool Touchable(in SoilParticle p) =>
            p.Dead == 0 && (p.Flags & FlagNoContacts) == 0 && (p.Kind == Mass || (p.Kind == Settle && (p.Flags & FlagLanded) != 0));

        /// <summary>A grain or a crumb that was going flat when the ground went from under it, and falls.</summary>
        private static bool FallsFlat(in SoilParticle p) =>
            p.Flat > 0f && (p.Flags & FlagLanded) == 0 && (p.Kind == Settle || (p.Kind == Spray && p.Flat < 1f));

        /// <summary>What <see cref="SoilParticle.Flat"/> says of a grain in flight after a step: that it has a way behind it, and how far the ground is (m).</summary>
        private static float OnItsWay(float clearance) => 1f + math.min(clearance, 1000f);

        /// <summary>Seconds since a settling grain or a crumb came to lie on the ground.</summary>
        private static float SinceLanded(in SoilParticle p) => p.Kind == Settle ? p.Age : SettleSeconds - (p.Life - p.Age);

        /// <summary>Seconds of going flat a grain on the ground has done in all (through every time it lay); or will have, so many seconds from now (back: less than 0).</summary>
        private static float GoneFlat(in SoilParticle p, float ahead = 0f)
        {
            var landed = (p.Flags & FlagLanded) != 0;
            if (p.Kind == Settle) return p.Flat + (landed ? math.max(p.Age + ahead, 0f) : 0f);
            if (!landed) return FallsFlat(p) ? p.Flat : 0f;
            return math.max(SinceLanded(p) + ahead, p.Flat < 1f ? p.Flat : 0f); // (it had gone as flat as that when it came down)
        }

        /// <summary>How much higher (m) a grain that falls straight down at this speed was so many seconds before — and it has not fallen for longer than since it was at rest.</summary>
        private static float Higher(float speed, float seconds)
        {
            var t = math.clamp(seconds, 0f, math.max(speed, 0f) / 9.81f);
            return (speed - 4.905f * t) * t;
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
            var bed = scale * MeshRadius * GrainInstance.Thickness(melted) * SettleBed - 0.004f * melted;
            var down = math.saturate(flat / DropSeconds);
            var settle = n * (bed - p.Radius);
            settle.y = math.min(settle.y, -shift); // (it comes down onto the ground: never up, on however steep a slope)
            return -(1f - down * down) * new float3(0, shift, 0) + down * down * settle;
        }

        /// <summary>A grain's mesh is drawn at this many times its radius (the unit clod mesh's RMS radius is 0.45).</summary>
        public const float DrawScale = 2.3f;

        /// <summary>A ground grain's own size factor (drawn only): 0.7–1.4, mostly small, from its seed.</summary>
        public static float SizeFactor(uint seed)
        {
            var x = (math.hash(new uint2(seed, 911u)) & 1023u) / 1023f;
            return 0.7f + 0.7f * (x * math.sqrt(x)); // x^1.5
        }

        /// <summary>How far below its place a ground grain drawn smaller than its radius sits (onto what carries it).</summary>
        public static float SitDown(float sizeFactor, float radius) => math.max(0f, 1f - sizeFactor) * radius * 0.9f;

        /// <summary>
        /// Where a grain is drawn, how big, how wet and how flat. <paramref name="shift"/>: how far below its place a
        /// grain of its size is drawn (small ones sit down onto what carries them). <paramref name="ahead"/>: all that goes by
        /// its age, and the ground it lies on, as they are so many seconds from now (back: less than 0), the last step being of <paramref name="step"/> seconds.
        /// </summary>
        private static void Draw(in SoilParticle p, float ahead, float step, out float3 position, out float scale, out uint wet, out uint melt, out float shift)
        {
            scale = p.Radius * DrawScale; // unit clod mesh (radius ≈ 0.45) → visual size ≈ collision size
            var seed = (uint)p.Seed; // not the index: grains get compacted, the look must stay with the grain
            position = p.Position;
            shift = 0f;
            wet = p.Wet;
            melt = 0u;
            // Broken ground is never one size: each grain keeps its own size factor (drawn only — the physics
            // stays on the collision radius). Flying crumbs range widely, mostly small with a few big chunks;
            // resting ground grains vary less (they lie packed) and small ones sit down onto what carries them.
            if (p.Kind == Mass || p.Kind == Settle)
            {
                var f = SizeFactor(seed);
                scale *= f;
                shift = SitDown(f, p.Radius);
                position.y -= shift;
                if (p.Kind == Mass)
                {
                    if (p.Age + ahead < PourSeconds && (p.Flags & FlagPours) != 0) scale *= math.smoothstep(0f, PourSeconds, p.Age + ahead);
                    return; // (a clod as it is: nothing else can be the matter with it)
                }
            }
            else if ((p.Look & LookFragment) == 0)
            {
                var x = (math.hash(new uint2(seed, 911u)) & 1023u) / 1023f;
                scale *= 0.4f + 1.5f * x * x;
            }

            var landed = (p.Flags & FlagLanded) != 0 && p.Kind != Homing;
            if (p.Kind == Homing && p.Age > 0f && (p.Flags & FlagHeave) == 0) scale *= 1f - math.smoothstep(SwallowedFrom, 1f, (p.Age + ahead) / p.Life);
            var going = landed || FallsFlat(p);
            if (going)
            {
                // Going into the ground. It keeps its size: first it comes down onto the ground as it is drawn
                // (To, found by the grain system against the mesh; without it, where the density says the
                // ground is), then it flattens along the ground's normal until it lies in it like a pat, dries,
                // and the shader takes its picture over to the ground's. (It used to shrink where it lay.) Only the
                // thin pat that is left draws in, to nothing. How far it
                // has gone is counted through every time it lay: the ground may move from under it and it falls and
                // lies again, and it is drawn on from where it was — not whole again, not up again.
                var flat = GoneFlat(p, ahead);
                var melted = Melted(flat);
                scale *= Remains(flat);
                var reach = scale * MeshRadius;
                var down = math.saturate(flat / DropSeconds);
                var start = p.Position - new float3(0, shift, 0);
                // On the ground it is drawn on, along the normal it is drawn along: both follow the ground smoothly. (Crumbs were drawn straight on what the host
                // said, another face of the ground every time it was redrawn: they jumped by twice their size at every scoop.)
                Ground(p, ahead, step, out var to, out var n);
                var rest = to + n * (reach * GrainInstance.Thickness(melted) * SettleBed - 0.004f * melted);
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
            HeldCount = (int)_stats[7];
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
                long mass = 0, units = 0, going = 0, lumps = 0, lumped = 0, held = 0;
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
                    if (p.Kind == Mass && (p.Flags & FlagAsleep) != 0 && p.Slept > p.AbsorbAt + HeldAfter) held++;
                }

                Stats[0] = n;
                Stats[7] = held;
                Stats[1] = mass;
                Stats[2] = units;
                Stats[3] = going;
                Stats[4] = lumps;
                Stats[5] = lumped;
            }
        }

        /// <summary>
        /// Hands what a queue holds over to a list (in Burst: a settling heap hands over thousands of crumbs a step), in the
        /// order of their cells — bottom layers first. (The grains write the queue from many threads, in a different order
        /// each run; ground laid at its angle runs on where the ground beside it is lower, so the order it is laid in
        /// decides where it lies, and the same blast came out a little different every time.)
        /// </summary>
        [BurstCompile]
        private struct DrainJob : IJob
        {
            public NativeQueue<ParticleDeposit> Queue;
            public NativeList<ParticleDeposit> Into;

            public void Execute()
            {
                var start = Into.Length;
                while (Queue.TryDequeue(out var given)) Into.Add(given);
                if (Into.Length - start > 1) Into.AsArray().GetSubArray(start, Into.Length - start).Sort(new DepositOrder());
            }
        }

        /// <summary>Deposits by cell, then material, units and coat: one order, whatever order they came in.</summary>
        private struct DepositOrder : System.Collections.Generic.IComparer<ParticleDeposit>
        {
            public int Compare(ParticleDeposit a, ParticleDeposit b)
            {
                if (a.Cell != b.Cell) return a.Cell < b.Cell ? -1 : 1;
                if (a.Material != b.Material) return a.Material < b.Material ? -1 : 1;
                if (a.Units != b.Units) return a.Units < b.Units ? -1 : 1;
                return a.Coated == b.Coated ? 0 : a.Coated ? 1 : -1;
            }
        }

        public void Dispose()
        {
            Wait();
            _begun = 0f;
            if (_particles.IsCreated) _particles.Dispose();
            if (_delta.IsCreated) _delta.Dispose();
            if (_stab.IsCreated) _stab.Dispose();
            if (_wake.IsCreated) _wake.Dispose();
            if (_hit.IsCreated) _hit.Dispose();
            if (_groundSeen.IsCreated) _groundSeen.Dispose();
            if (_lying.IsCreated) _lying.Dispose();
            if (_clearSeen.IsCreated) _clearSeen.Dispose();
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
            Instances = default; // (a property hands out a copy: disposing it does not clear this one, and a second Dispose threw)
            if (_breakSpeed.IsCreated) _breakSpeed.Dispose();
            if (_stats.IsCreated) _stats.Dispose();
            if (_breaks.IsCreated) _breaks.Dispose();
            if (_emit.IsCreated) _emit.Dispose();
            if (_noVertex.IsCreated) _noVertex.Dispose();
            if (_fracture.IsCreated) _fracture.Dispose();
            if (_noFracture.IsCreated) _noFracture.Dispose();
            if (_solids.IsCreated) _solids.Dispose();
            if (_rows.IsCreated) _rows.Dispose();
        }


        // ------------------------------------------------------------------ voxel field

        /// <summary>
        /// What one look at the ground as it is drawn found at a point (<see cref="DensityField.Penetration(float3, float,
        /// out float3, out float, out DrawnLook)"/>): whether a face was drawn within a cell, the nearest one's distance
        /// (voxels, + out of the ground), its nearest point and the way out there.
        /// </summary>
        private struct DrawnLook
        {
            public float3 At, Nearest, Face;
            public float Distance;
            public bool Seen, Found;
        }

        /// <summary>The voxel density as a signed distance (trilinear, the same values Surface Nets meshes).</summary>
        private unsafe struct DensityField
        {
            [ReadOnly] public NativeArray<byte> Density;
            [ReadOnly] public NativeArray<byte> Liquid;
            public int SizeX, SizeY, SizeZ;
            public float VoxelSize;
            public float3 Origin;
            /// <summary>
            /// <see cref="VoxelGrid.NativeVertex"/> (when <see cref="Drawn"/>): where the ground's mesh has its vertex in
            /// each cell. The grains lie on the ground as it is drawn — a heap's fresh mound is drawn up to ~0.4 m off its
            /// lumpy density, and grains lying on the density lay in the air over it.
            /// </summary>
            [ReadOnly] public NativeArray<int> Vertex;
            public bool Drawn;
            /// <summary>
            /// Where in <see cref="Vertex"/> its blocks' bounds start (after the cells; 0: none), and how many blocks there
            /// are along x and z (<see cref="VoxelGrid.VertexBlock"/>).
            /// </summary>
            public int BoundsAt, BlocksX, BlocksZ;
            /// <summary><see cref="VoxelGrid.NativeCeiling"/>: how high each column's ground may stand under the solid boxes.</summary>
            [ReadOnly] public NativeArray<float> Ceiling;
            public bool HasCeiling;

            /// <summary>
            /// Whether <paramref name="units"/> of ground given back at <paramref name="world"/> have no room in their column:
            /// a solid box over it, or one a cell away, lies too low (<see cref="VoxelGrid.SetSolids"/>). There a clod stays
            /// a clod.
            /// </summary>
            public bool Roofed(float3 world, int units)
            {
                if (!HasCeiling) return false;
                var c = (int3)math.round(ToVoxel(world));
                c.x = math.clamp(c.x, 0, SizeX - 1);
                c.z = math.clamp(c.z, 0, SizeZ - 1);
                var cap = Ceiling[c.z * SizeX + c.x];
                if (math.isinf(cap)) return false;
                var level = VoxelGrid.ColumnLevel(Density.AsReadOnlySpan(), SizeX, SizeY, SizeZ, c.x, c.z, c.y, 8);
                return level + units / 255f > cap;
            }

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

            /// <summary>The vertex the mesh draws in a cell (grid space), if it is drawn.</summary>
            private bool Corner(int3 c, out float3 at)
            {
                at = default;
                if (c.x < 0 || c.y < 0 || c.z < 0 || c.x >= SizeX || c.y >= SizeY || c.z >= SizeZ) return false;
                var packed = Vertex[(c.y * SizeZ + c.z) * SizeX + c.x];
                if ((packed & VoxelGrid.HasVertex) == 0) return false;
                at = VoxelGrid.UnpackVertex(packed, c.x, c.y, c.z);
                return true;
            }

            /// <summary>
            /// The quad the mesher drew across the edge from grid point <paramref name="g"/> along an axis (0 = x, 1 = y,
            /// 2 = z): the vertices of the four cells round the edge, in <see cref="SurfaceNetsJob"/>'s order. False if one of
            /// them is not drawn (a chunk beside it is not meshed yet).
            /// </summary>
            private bool QuadOf(int3 g, int axis, out float3 a, out float3 b, out float3 c, out float3 d)
            {
                int3 ca, cb, cd;
                if (axis == 0)
                {
                    ca = g + new int3(0, -1, -1);
                    cb = g + new int3(0, 0, -1);
                    cd = g + new int3(0, -1, 0);
                }
                else if (axis == 1)
                {
                    ca = g + new int3(-1, 0, -1);
                    cb = g + new int3(-1, 0, 0);
                    cd = g + new int3(0, 0, -1);
                }
                else
                {
                    ca = g + new int3(-1, -1, 0);
                    cb = g + new int3(0, -1, 0);
                    cd = g + new int3(-1, 0, 0);
                }

                b = c = d = default;
                return Corner(ca, out a) && Corner(cb, out b) && Corner(g, out c) && Corner(cd, out d);
            }

            /// <summary>
            /// <see cref="QuadOf"/> for an edge whose four cells are on the grid: read off it at <paramref name="j"/> (the
            /// edge's own cell) less a stride (<paramref name="strideY"/> a layer, <paramref name="strideZ"/> a row).
            /// </summary>
            private static bool QuadAt(int* vertex, int j, int strideY, int strideZ, int3 g, int axis, out float3 a, out float3 b, out float3 c,
                out float3 d)
            {
                int ja, jb, jd;
                int3 ca, cb, cd;
                if (axis == 0)
                {
                    ja = j - strideY - strideZ;
                    ca = g + new int3(0, -1, -1);
                    jb = j - strideZ;
                    cb = g + new int3(0, 0, -1);
                    jd = j - strideY;
                    cd = g + new int3(0, -1, 0);
                }
                else if (axis == 1)
                {
                    ja = j - 1 - strideZ;
                    ca = g + new int3(-1, 0, -1);
                    jb = j - 1;
                    cb = g + new int3(-1, 0, 0);
                    jd = j - strideZ;
                    cd = g + new int3(0, 0, -1);
                }
                else
                {
                    ja = j - 1 - strideY;
                    ca = g + new int3(-1, -1, 0);
                    jb = j - strideY;
                    cb = g + new int3(0, -1, 0);
                    jd = j - 1;
                    cd = g + new int3(-1, 0, 0);
                }

                b = c = d = default;
                return VertexOf(vertex[ja], ca, out a) && VertexOf(vertex[jb], cb, out b) && VertexOf(vertex[j], g, out c) && VertexOf(vertex[jd], cd, out d);
            }

            /// <summary>
            /// The lowest and highest offset (<see cref="VoxelGrid.VertexUnit"/>s) along an edge of the four vertices
            /// round it (<see cref="QuadAt"/>): false if one of them was not drawn (the edge has no quad).
            /// </summary>
            private static bool AlongEdge(int* vertex, int j, int strideY, int strideZ, int axis, out int lowest, out int highest)
            {
                int ja, jb, jd;
                if (axis == 0)
                {
                    ja = j - strideY - strideZ;
                    jb = j - strideZ;
                    jd = j - strideY;
                }
                else if (axis == 1)
                {
                    ja = j - 1 - strideZ;
                    jb = j - 1;
                    jd = j - strideZ;
                }
                else
                {
                    ja = j - 1 - strideY;
                    jb = j - strideY;
                    jd = j - 1;
                }

                var w = new int4(vertex[ja], vertex[jb], vertex[j], vertex[jd]);
                var o = (w << (24 - 8 * axis)) >> 24; // (each one's offset along the edge, its sign kept)
                lowest = math.cmin(o);
                highest = math.cmax(o);
                return math.all((w & VoxelGrid.HasVertex) != 0);
            }

            private static bool VertexOf(int packed, int3 c, out float3 at)
            {
                at = default;
                if ((packed & VoxelGrid.HasVertex) == 0) return false;
                at = VoxelGrid.UnpackVertex(packed, c.x, c.y, c.z);
                return true;
            }


            /// <summary>Most faces round a grain <see cref="Penetration"/> resolves it against at once.</summary>
            private const int MaxFaces = 24;

            /// <summary>
            /// The ground as it is drawn round a point (voxel units): the faces the mesher drew there (the edges it drew
            /// across, the vertices it drew — <see cref="VoxelGrid.NativeVertex"/>), the very triangles the collider is
            /// cooked from. Out: the signed distance to the nearest of them (+ out of the ground, − in it), its nearest
            /// point and its outward normal; and (<paramref name="faces"/>, up to <paramref name="max"/>) the triangles
            /// within <paramref name="reach"/> of the point, their outward normals after them. False where no face is drawn
            /// within a cell or so (in the air, deep in the ground, not drawn yet): there the density stands for the ground.
            /// </summary>
            [Unity.Burst.CompilerServices.SkipLocalsInit] // (what is gathered is read only as far as it was written)
            private bool DrawnFaces(float3 v, float reach, float3* faces, int max, out int count, out float distance, out float3 nearest, out float3 normal)
            {
                count = 0;
                distance = 0f;
                nearest = v;
                normal = new float3(0f, 1f, 0f);
                if (!Drawn) return false;
                // Past the field's sides none of it is drawn — its rim stands on them, and what is beyond is the host's
                // ground, built to the rim: there the density, its sides carried on outward, stands for the ground. (Read off
                // the rim's faces — slivers in a side's plane where the surface lies on a row of samples, a hair over the
                // iso here and under it there — a find thrown past the side onto the ground beyond, a few centimetres over
                // the rim, was taken for 0.1–0.4 m in the ground, put back on it every physics step and taken again.)
                if (v.x < 0f || v.z < 0f || v.x > SizeX - 1 || v.z > SizeZ - 1) return false;
                var c0 = (int3)math.floor(v) - 1;
                // (Only a face nearer than a cell is ever the answer — past that the density stands for the ground —
                // so the quads farther than that are passed over by their bounds from the start.)
                var best = 1f + 2e-7f;
                var square = 0f;
                var pseudo = float3.zero;
                var any = false;
                var inside = math.all(c0 >= 0) && c0.x + 3 < SizeX && c0.y + 3 < SizeY && c0.z + 3 < SizeZ;
                var vertex = (int*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Vertex);
                // A block a cell clear of the grid's low sides has its quads' corners on the grid too: they are read
                // straight off it, a stride from their edge's cell. (Each corner looked up anew — checked against the
                // grid's sides, its place worked out from its three coordinates — cost most of a look at a heap, where
                // fifteen quads round a grain are read to find the one or two under it.)
                var clear = inside && math.all(c0 >= 1);
                // How far the vertices of the cells round the block (c0 − 1 … c0 + 3) may lie off their cells' middles, by
                // their blocks' bounds (VoxelGrid.NativeVertex, after the cells): a quad's corners are the vertices of the
                // four cells round its edge, so where it can be is known without reading it. A row, a point of a row, a
                // quad that cannot be nearer than the nearest face found so far nor within reach is passed over unread —
                // as it would be once read, by its own bounds: the answer is the same. (A grain lying on a heap read
                // sixteen quads to find the one or two under it.) A millimetre over the bounds keeps it so whatever the
                // rounding. (Of a block off the grid's sides in part, the blocks of its part on the grid: a cell off it has
                // nothing drawn.)
                var bounded = BoundsAt > 0;
                var m = float3.zero;
                var faced = 0xF; // (which of the block's four layers have a face drawn from a cell)
                if (bounded)
                {
                    var size = new int3(SizeX, SizeY, SizeZ);
                    if (math.any(c0 + 3 < 0) || math.any(c0 - 1 >= size)) return false; // (wholly off the grid)
                    // (Cells c0 − 1 … c0 + 3 lie in two blocks along each axis at most: the eight are read, the second of
                    // an axis read again where there is one.)
                    var b0 = math.max(c0 - 1, 0) / VoxelGrid.VertexBlock;
                    var b1 = math.min(c0 + 3, size - 1) / VoxelGrid.VertexBlock;
                    var step = new int3(b1.x - b0.x, (b1.y - b0.y) * BlocksZ * BlocksX, (b1.z - b0.z) * BlocksX);
                    var at0 = vertex + BoundsAt + (b0.y * BlocksZ + b0.z) * BlocksX + b0.x;
                    var low4 = new int4(at0[0], at0[step.x], at0[step.z], at0[step.z + step.x]); // the lower layer of blocks
                    var at1 = at0 + step.y;
                    var high4 = new int4(at1[0], at1[step.x], at1[step.z], at1[step.z + step.x]); // the upper (or the lower again)
                    var farthest = new int3(math.cmax(math.max(low4 & 0xFF, high4 & 0xFF)), math.cmax(math.max((low4 >> 8) & 0xFF, (high4 >> 8) & 0xFF)),
                        math.cmax(math.max((low4 >> 16) & 0xFF, (high4 >> 16) & 0xFF)));
                    var lowLayers = ((low4.x | low4.y | low4.z | low4.w) >> 24) & 0xFF;
                    var highLayers = ((high4.x | high4.y | high4.z | high4.w) >> 24) & 0xFF;
                    // (bit y − b0.y · 8: a layer of these blocks with a face drawn from a cell)
                    var drawnLayers = (long)(lowLayers | (step.y != 0 ? highLayers << VoxelGrid.VertexBlock : 0));
                    // The block's layers c0.y … c0.y + 3 among them (c0.y − b0.y · 8 is −3 … 8: none under the grid).
                    var first = c0.y - b0.y * VoxelGrid.VertexBlock;
                    faced = (int)(((drawnLayers << 8) >> (first + 8)) & 0xF);
                    var layers = faced;

                    // No face drawn from any cell of the block's layers, in the blocks round it: a grain in the air (or deep
                    // in the ground) has nothing to look for — known from these few blocks, without reading its cells.
                    if (layers == 0) return false;
                    m = (float3)farthest * VoxelGrid.VertexUnit + 1e-3f;
                }

                // The block's rows with an edge drawn across them, at one pass (bit y · 4 + z): with none — a grain in the
                // air, deep in a heap — there is nothing to look for. (Row by row, in the order below, a grain in the air
                // took sixteen looks to find that out.)
                var rows = 0xFFFF;
                if (inside)
                {
                    rows = 0;
                    for (var y = 0; y < 4; y++)
                    {
                        if (((faced >> y) & 1) == 0) continue; // (a layer with no face drawn in its blocks: not read)
                        for (var z = 0; z < 4; z++)
                        {
                            var at = *(int4*)(vertex + ((c0.y + y) * SizeZ + c0.z + z) * SizeX + c0.x); // (its four cells at once)
                            if (((at.x | at.y | at.z | at.w) & VoxelGrid.Edges) != 0) rows |= 1 << (y * 4 + z);
                        }
                    }

                    if (rows == 0) return false;
                }
                else
                {
                    // Off the grid's sides in part (a grain over its top, at its edge): the rows of the part on it. (Each of
                    // the sixteen rows was gone through point by point — a grain thrown over the grid's top took the
                    // longest look of all to find nothing there.)
                    rows = 0;
                    var x0 = math.max(c0.x, 0);
                    var x1 = math.min(c0.x + 3, SizeX - 1);
                    for (var y = math.max(-c0.y, 0); y < 4 && c0.y + y < SizeY; y++)
                    for (var z = math.max(-c0.z, 0); z < 4 && c0.z + z < SizeZ; z++)
                    {
                        var at = ((c0.y + y) * SizeZ + c0.z + z) * SizeX;
                        for (var x = x0; x <= x1; x++)
                        {
                            if ((Vertex[at + x] & VoxelGrid.Edges) == 0) continue;
                            rows |= 1 << (y * 4 + z);
                            break;
                        }
                    }

                    if (rows == 0) return false;
                }

                // How far the point is from where each layer, row and point of the block may have its quads, along each
                // axis (squared; voxels): a cell's quads lie within it and half a cell round it, by the blocks' bounds —
                // along an edge, in the edge's own cell. (Worked out once for the block: the walk below asked it of every
                // row, point and edge anew.)
                var cull = stackalloc float[24]; // x, y, z across; x, y, z along an edge; four of each
                if (bounded)
                {
                    var k4 = new float4(0f, 1f, 2f, 3f);
                    for (var a = 0; a < 3; a++)
                    {
                        var g4 = c0[a] + k4;
                        var across = math.max(0f, math.max(g4 - 0.5f - m[a] - v[a], v[a] - (g4 + 0.5f + m[a])));
                        var along = math.max(0f, math.max(g4 + 0.5f - m[a] - v[a], v[a] - (g4 + 0.5f + m[a])));
                        *(float4*)(cull + a * 4) = across * across;
                        *(float4*)(cull + 12 + a * 4) = along * along;
                    }
                }
                else UnsafeUtility.MemClear(cull, 24 * sizeof(float)); // (no bounds: nothing is passed over)

                // Nearest first: the point's own layer of the block, then the nearer of those beside it; in each, the rows
                // and the points of a row nearest it first. The nearest face found early, the quads farther than it (and
                // than the reach) are passed over by their bounds before their triangles are looked at. (In the block's
                // own order, a point on flat ground looked at a dozen triangles before the one under it.) The orders, a
                // nibble each: the block's index of the nearest, the next…
                var f = v - math.floor(v);
                var ox = f.x < 0.5f ? 0x3021 : 0x0312; // 1, 2, 0, 3 or 2, 1, 3, 0
                var oz = f.z < 0.5f ? 0x3021 : 0x0312;
                var oy = f.y < 0.5f ? 0x3201 : 0x3021; // 1, 0, 2, 3 or 1, 2, 0, 3
                var reach2 = reach * reach;
                for (var ry = 0; ry < 4; ry++)
                {
                    var y = (oy >> (ry * 4)) & 3;
                    for (var rz = 0; rz < 4; rz++)
                    {
                        var z = (oz >> (rz * 4)) & 3;
                        if ((rows & (1 << (y * 4 + z))) == 0) continue; // (a row of the block with nothing drawn across it)
                        // (Whichever way its quads face, they lie within these heights and depths.)
                        var row = cull[4 + y] + cull[8 + z];
                        if (row > math.max(best + 1e-6f, reach2)) continue;
                        for (var rx = 0; rx < 4; rx++)
                        {
                            var x = (ox >> (rx * 4)) & 3;
                            if (cull[x] + row > math.max(best + 1e-6f, reach2)) continue;
                            var g = c0 + new int3(x, y, z);
                            int bits;
                            var j = 0;
                            if (inside)
                            {
                                j = (g.y * SizeZ + g.z) * SizeX + g.x;
                                bits = vertex[j];
                            }
                            else
                            {
                                if (g.x < 0 || g.y < 0 || g.z < 0 || g.x >= SizeX || g.y >= SizeY || g.z >= SizeZ) continue;
                                bits = Vertex[(g.y * SizeZ + g.z) * SizeX + g.x];
                            }

                            if ((bits & VoxelGrid.Edges) == 0) continue;
                            var solid = (bits & VoxelGrid.CornerSolid) != 0;
                            for (var axis = 0; axis < 3; axis++)
                            {
                                if ((bits & (VoxelGrid.EdgeX << axis)) == 0) continue;
                                // (Across its edge it lies in the cells either side; along it, in the edge's own cell.)
                                var edge = (axis == 0 ? cull[12 + x] : cull[x]) + (axis == 1 ? cull[16 + y] : cull[4 + y]) + (axis == 2 ? cull[20 + z] : cull[8 + z]);
                                if (edge > math.max(best + 1e-6f, reach2)) continue;
                                if (clear)
                                {
                                    // Its four corners lie at one height along its edge (their cells' middles are a layer,
                                    // a row or a column): from their offsets along it alone, before they are read whole,
                                    // a quad the blocks' bounds let by is passed over if it lies too high or low (a grain
                                    // on a heap: the quads of the cells round it, which the bounds take for a cell deep).
                                    if (!AlongEdge(vertex, j, SizeX * SizeZ, SizeX, axis, out var lowest, out var highest)) continue; // (no quad)
                                    var mid = g[axis] + 0.5f;
                                    var along = math.max(0f, math.max(mid + lowest * VoxelGrid.VertexUnit - v[axis], v[axis] - (mid + highest * VoxelGrid.VertexUnit)));
                                    var across = edge - (axis == 0 ? cull[12 + x] : axis == 1 ? cull[16 + y] : cull[20 + z]);
                                    if (across + along * along > math.max(best + 1e-6f, reach2) + 1e-5f) continue;
                                }

                                float3 a, b, c, d;
                                if (clear ? !QuadAt(vertex, j, SizeX * SizeZ, SizeX, g, axis, out a, out b, out c, out d) : !QuadOf(g, axis, out a, out b, out c, out d))
                                    continue;
                                any = true;
                                var lo = math.min(math.min(a, b), math.min(c, d));
                                var hi = math.max(math.max(a, b), math.max(c, d));
                                var outside = math.lengthsq(math.max(math.max(lo - v, v - hi), 0f));
                                if (outside > best + 1e-6f && outside > reach * reach) continue; // neither the nearest nor within reach
                                // (Cut and wound as the meshers cut and wind it, VoxelGrid.QuadCut: each face's front out
                                // of the ground — the very triangles the collider has.)
                                var cut = VoxelGrid.QuadCut(a, b, c, d, axis, g, out var squashed);
                                VoxelGrid.Windings(a, b, c, d, cut, squashed, solid, (bits & (VoxelGrid.TurnX << axis)) != 0, out var first, out var second);
                                if ((cut & VoxelGrid.QuadOtherDiagonal) != 0)
                                {
                                    Face(v, a, first ? b : d, first ? d : b, reach, faces, max, ref count, ref best, ref square, ref pseudo, ref nearest);
                                    Face(v, b, second ? c : d, second ? d : c, reach, faces, max, ref count, ref best, ref square, ref pseudo, ref nearest);
                                }
                                else
                                {
                                    Face(v, a, first ? b : c, first ? c : b, reach, faces, max, ref count, ref best, ref square, ref pseudo, ref nearest);
                                    Face(v, a, second ? c : d, second ? d : c, reach, faces, max, ref count, ref best, ref square, ref pseudo, ref nearest);
                                }
                            }
                        }
                    }
                }

                // Every face within a cell of the point is among those looked at (their edges lie in the 4×4×4 block round it);
                // one farther may not be the nearest, nor tell the side — there the density stands for the ground. (A point
                // a metre over a meadow saw only a far face's corner and was taken for deep in the ground.)
                if (!any || best >= 1f) return false;
                var dist = math.sqrt(best);
                var over = math.dot(v - nearest, pseudo) >= 0f;
                distance = over ? dist : -dist;
                // The way out: from the point straight to its nearest point and on (on the surface itself, its pseudo-normal).
                normal = dist > 1e-4f ? (over ? v - nearest : nearest - v) / dist : math.normalizesafe(pseudo, new float3(0f, 1f, 0f));
                return true;
            }

            /// <summary>
            /// A triangle against a point: kept if its nearest point is the nearest so far, and kept in the list if within
            /// reach. The faces that share the nearest point add their normals into its pseudo-normal — weighted by their
            /// angle there where it is a corner (Bærentzen &amp; Aanæs, "Signed distance computation using the angle weighted
            /// pseudonormal", 2005): the side of it the point is on is in or out of the ground, wherever on the faces the
            /// nearest point lies. (By one face's side alone, a point under a corner where a steep or folded face meets the
            /// top was taken for out of the ground — the corners of a lumpy heap, a crater's rim.) Of two as near at points a
            /// hair apart, the nearest is the face the point is more squarely off (<paramref name="square"/>: 1 straight off
            /// it): there the point's foot lies in the face, not pushed onto its edge, and its side is the point's. (A point
            /// over a sliver folded under the top lies straight over the top just inside its edge and off the sliver's edge
            /// as near: by whichever was looked at first, it was in the ground.)
            /// </summary>
            private static void Face(float3 v, float3 a, float3 b, float3 c, float reach, float3* faces, int max, ref int count,
                ref float best, ref float square, ref float3 pseudo, ref float3 nearest)
            {
                var n = math.cross(b - a, c - a);
                var len2 = math.lengthsq(n);
                if (len2 < 1e-16f) return;
                var q = NearestOnTriangle(v, a, b, c);
                var d2 = math.lengthsq(v - q);
                bool tie = false, nearer = false, level = false;
                if (d2 <= best + 1e-4f)
                {
                    // (As near: within a hair — 5e-5 of a cell, what floats tell on a grid hundreds of cells wide.)
                    var hair = 1e-4f * math.sqrt(best) + 1e-7f;
                    tie = d2 <= best + hair && math.lengthsq(q - nearest) <= 1e-8f;
                    nearer = !tie && d2 < best - hair;
                    level = !tie && !nearer && d2 <= best + hair; // (as near, at another point)
                }

                var keep = faces != null && count < max && d2 < reach * reach;
                if (!nearer && !tie && !level && !keep) return; // (its normal is not needed: most faces looked at end here)
                n /= math.sqrt(len2);
                var facing = d2 > 1e-12f ? math.abs(math.dot(v - q, n)) * math.rsqrt(d2) : 0f;
                if (level && facing > square) nearer = true;
                if (nearer)
                {
                    best = d2;
                    nearest = q;
                    pseudo = n * CornerAngle(q, a, b, c);
                    square = facing;
                }
                else if (tie)
                {
                    best = math.min(best, d2);
                    pseudo += n * CornerAngle(q, a, b, c);
                    square = math.max(square, facing);
                }

                if (!keep) return;
                faces[count * 4] = a;
                faces[count * 4 + 1] = b;
                faces[count * 4 + 2] = c;
                faces[count * 4 + 3] = n;
                count++;
            }

            /// <summary>
            /// The weight of a face's normal in the pseudo-normal at a point on it: its angle there if the point is one of its
            /// corners, π on an edge or inside (the two faces of an edge weigh alike).
            /// </summary>
            private static float CornerAngle(float3 q, float3 a, float3 b, float3 c)
            {
                const float same = 1e-8f;
                if (math.lengthsq(q - a) <= same) return Angle(b - a, c - a);
                if (math.lengthsq(q - b) <= same) return Angle(c - b, a - b);
                if (math.lengthsq(q - c) <= same) return Angle(a - c, b - c);
                return math.PI;
            }

            private static float Angle(float3 u, float3 w) => math.acos(math.clamp(math.dot(math.normalizesafe(u), math.normalizesafe(w)), -1f, 1f));

            /// <summary>The nearest point of a triangle to a point (Ericson, Real-Time Collision Detection, 5.1.5).</summary>
            private static float3 NearestOnTriangle(float3 p, float3 a, float3 b, float3 c)
            {
                float3 ab = b - a, ac = c - a, ap = p - a;
                float d1 = math.dot(ab, ap), d2 = math.dot(ac, ap);
                if (d1 <= 0f && d2 <= 0f) return a;
                var bp = p - b;
                float d3 = math.dot(ab, bp), d4 = math.dot(ac, bp);
                if (d3 >= 0f && d4 <= d3) return b;
                var vc = d1 * d4 - d3 * d2;
                if (vc <= 0f && d1 >= 0f && d3 <= 0f) return a + ab * (d1 / (d1 - d3));
                var cp = p - c;
                float d5 = math.dot(ab, cp), d6 = math.dot(ac, cp);
                if (d6 >= 0f && d5 <= d6) return c;
                var vb = d5 * d2 - d1 * d6;
                if (vb <= 0f && d2 >= 0f && d6 <= 0f) return a + ac * (d2 / (d2 - d6));
                var va = d3 * d6 - d5 * d4;
                if (va <= 0f && d4 - d3 >= 0f && d5 - d6 >= 0f) return b + (c - b) * ((d4 - d3) / (d4 - d3 + (d5 - d6)));
                var denom = 1f / (va + vb + vc);
                return a + ab * (vb * denom) + ac * (vc * denom);
            }

            /// <summary>
            /// The ground as it is drawn round a point (voxel units): the signed distance to the faces the mesher drew
            /// there (+ out of the ground, − in it), the nearest point and its face's outward normal. False where none is
            /// drawn within a cell or so: there the density stands for the ground.
            /// </summary>
            public bool Surface(float3 v, out float distance, out float3 nearest, out float3 normal) =>
                DrawnFaces(v, 0f, null, 0, out _, out distance, out nearest, out normal);

            /// <summary>
            /// How far a ball (voxel units) must move to be out of the ground as it is drawn: in it, straight out by the
            /// nearest way; on it, off every face it reaches at once (a few rounds), so one lying in the crease between two
            /// faces rests on both — not knocked from one to the other and back every step. False where no face is drawn
            /// round it (the density stands for the ground there).
            /// </summary>
            [Unity.Burst.CompilerServices.SkipLocalsInit] // (the faces are read only as far as they were written)
            private bool PushOut(float3 v, float radius, out float3 push, out float3 face, out float distance, out float3 nearest)
            {
                push = float3.zero;
                if (!Drawn)
                {
                    // (Nothing drawn: no room is made for faces — every look at the ground in flight paid for it.)
                    face = new float3(0f, 1f, 0f);
                    distance = 0f;
                    nearest = v;
                    return false;
                }

                var faces = stackalloc float3[MaxFaces * 4];
                if (!DrawnFaces(v, radius, faces, MaxFaces, out var count, out distance, out nearest, out face)) return false;
                if (distance < 0f)
                {
                    push = nearest + face * radius - v; // in the ground: out to the surface the nearest way, and its size on
                    return true;
                }

                var at = v;
                for (var round = 0; round < 3; round++)
                {
                    var moved = false;
                    for (var t = 0; t < count; t++)
                    {
                        var n = faces[t * 4 + 3];
                        var q = NearestOnTriangle(at, faces[t * 4], faces[t * 4 + 1], faces[t * 4 + 2]);
                        var d = at - q;
                        if (math.dot(d, n) < 0f) continue; // behind it: the ground beyond its edge is another face's
                        var dist = math.length(d);
                        if (dist >= radius - 1e-5f) continue;
                        at += (dist > 1e-5f ? d / dist : n) * (radius - dist);
                        moved = true;
                    }

                    if (!moved) break;
                }

                push = at - v;
                return true;
            }

            /// <summary>
            /// The density of the ground as it is drawn at a point (voxel units): in or out of the faces the mesher drew
            /// there (<see cref="Surface"/>) — elsewhere the density itself.
            /// </summary>
            public float SampleDrawn(float3 v)
            {
                if (Surface(v, out var distance, out _, out _)) return distance <= 0f ? 255f : 0f;
                return Sample(v);
            }

            /// <summary>
            /// Pushes a sphere out of the ground. Returns penetration (m, 0 = free) and the outward normal. Distance from
            /// density: (Iso − ρ) / |∇ρ| — exact for the generator's linear ramps, close for carved and deposited ground.
            /// </summary>
            public float Penetration(float3 world, float radius, out float3 normal) => Penetration(world, radius, out normal, out _);

            /// <summary>
            /// <see cref="Penetration(float3, float, out float3)"/>, and how far the sphere is from touching the ground when it
            /// is free (m; 0 in it, <see cref="float.MaxValue"/> far from any): one look answers both "how deep" and "within a
            /// skin of it".
            /// </summary>
            public float Penetration(float3 world, float radius, out float3 normal, out float clearance) =>
                Penetration(world, radius, out normal, out clearance, out _);

            /// <summary>How much more than <see cref="ContactSkin"/> a grain must be clear of the ground for a look to be kept (m).</summary>
            private const float SeenSkin = ContactSkin + 1e-3f;

            /// <summary>
            /// <see cref="Penetration(float3, float, out float3, out float)"/> for a grain that may have looked at the ground
            /// already this step: <paramref name="seen"/> is where a look found it clear of the ground as it is drawn, and how
            /// far its centre was from the nearest face (m; x not a number: none). Moved less than that, less its radius and a
            /// skin, and still in the same cell, it is clear of it still: the same faces are looked at (the ground does not
            /// change within a step), none can have come nearer than it moved, and it crossed none of them. That is what a look
            /// would answer, but for the clearance, given as at least what it is: every use of it asks only whether the grain
            /// is within <see cref="ContactSkin"/>. A look that finds it clear by more than a skin is kept in
            /// <paramref name="seen"/> (by the distance of its centre: a grain flying to a target shrinks as it goes). (Every
            /// grain in flight near the ground, or rolling down a heap, looked at it up to four times a step.)
            /// </summary>
            public float Penetration(float3 world, float radius, out float3 normal, out float clearance, ref float4 seen)
            {
                if (seen.w > 0f)
                {
                    var moved = math.length(world - seen.xyz);
                    var gap = seen.w - moved - radius; // (at least its clearance here)
                    if (gap > SeenSkin && seen.w + moved < VoxelSize * 0.999f && math.all(math.floor(ToVoxel(world)) == math.floor(ToVoxel(seen.xyz))))
                    {
                        // (Its nearest face here is within a cell, in the block round its cell: a look would find it.)
                        normal = new float3(0f, 1f, 0f);
                        clearance = gap;
                        return 0f;
                    }
                }

                var pen = Penetration(world, radius, out normal, out clearance, out var look);
                if (look.Found && pen <= 0f && clearance > SeenSkin) seen = new float4(world, look.Distance * VoxelSize);
                return pen;
            }

            /// <summary>
            /// <see cref="Penetration(float3, float, out float3, out float)"/>, and what it saw of the ground as it is drawn
            /// there (<see cref="Touches(float3, float, out float3, in DrawnLook)"/> at the same point takes it from it).
            /// </summary>
            public float Penetration(float3 world, float radius, out float3 normal, out float clearance, out DrawnLook look)
            {
                normal = new float3(0, 1, 0);
                clearance = float.MaxValue;
                var v = ToVoxel(world);
                var found = PushOut(v, radius / VoxelSize, out var push, out var face, out var distance, out var nearest);
                look = new DrawnLook { At = world, Seen = true, Found = found, Distance = distance, Nearest = nearest, Face = face };
                if (found)
                {
                    // Out of the ground as it is drawn.
                    var depth = math.length(push);
                    if (depth < 1e-6f)
                    {
                        clearance = math.max(0f, distance * VoxelSize - radius);
                        return 0f;
                    }

                    clearance = 0f;
                    normal = push / depth;
                    return depth * VoxelSize;
                }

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
                    if (d < VoxelGrid.Iso) return 0f;
                    clearance = 0f;
                    return radius + VoxelSize * 0.25f;
                }

                normal = -grad / len;
                var dist = (VoxelGrid.Iso - d) / math.max(len, 24f) * VoxelSize; // + outside, − inside (m)
                var pen = radius - dist;
                clearance = math.max(0f, -pen);
                return pen > 0f ? pen : 0f;
            }

            /// <summary>
            /// Whether a sphere really reaches the ground: the density itself is read at its centre and round its lower
            /// half and sides — no extrapolation, unlike <see cref="Penetration"/>, which takes a faint bump of density
            /// (a part-filled cell that draws no surface) for ground a few centimetres away. Out: the ground's outward
            /// normal where it is reached.
            /// </summary>
            public bool Touches(float3 world, float radius, out float3 normal) => Touches(world, radius, out normal, default);

            /// <summary>
            /// <see cref="Touches(float3, float, out float3)"/>, the ground as it is drawn taken from <paramref name="look"/>
            /// if it was looked at at this very point (<see cref="Penetration(float3, float, out float3, out float, out DrawnLook)"/>):
            /// the nearest face, its distance and side do not depend on how far round the point the faces were gathered.
            /// </summary>
            public bool Touches(float3 world, float radius, out float3 normal, in DrawnLook look)
            {
                normal = new float3(0, 1, 0);
                var v = ToVoxel(world);
                bool faced;
                float distance;
                float3 nearest, face;
                if (look.Seen && math.all(look.At == world))
                {
                    faced = look.Found;
                    distance = look.Distance;
                    nearest = look.Nearest;
                    face = look.Face;
                }
                else faced = Surface(v, out distance, out nearest, out face);

                if (faced)
                {
                    var away = v - nearest;
                    normal = distance > 1e-4f && math.lengthsq(away) > 1e-10f ? math.normalize(away) : face;
                    return distance * VoxelSize <= radius;
                }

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
            /// <summary>How far the capsule moved in one substep (m): the robot walking.</summary>
            public float3 Move;

            /// <summary>
            /// The normal of its round top leans out from the axis by at least <see cref="CapsuleShed"/>: nothing lies on
            /// the robot's head — a clod that comes down on it right over the axis rolls off too (one way or another, by
            /// <paramref name="seed"/>), as off a head that is never quite still.
            /// </summary>
            public float3 Shed(float3 p, float3 n, uint seed)
            {
                if (p.y <= B.y) return n;
                var side = new float2(n.x, n.z);
                var lean = math.length(side);
                if (lean >= CapsuleShed) return n;
                var away = lean > 1e-4f ? side / lean : new float2(math.cos(seed * 0.618f * 2f * math.PI), math.sin(seed * 0.618f * 2f * math.PI));
                return new float3(away.x * CapsuleShed, math.sqrt(1f - CapsuleShed * CapsuleShed), away.y * CapsuleShed);
            }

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

        /// <summary>
        /// A clod lying still (moving slower than <see cref="SwallowStill"/>, m/s) and old enough not to have been born in
        /// the ground: ground that grows into it does not lift it (it swallows it, <see cref="SwallowDepth"/>).
        /// </summary>
        private static bool LiesStill(in SoilParticle p, float speed) => p.Kind == Mass && p.Age >= SwallowAge && speed < SwallowStill;

        /// <summary>Pushes a grain out of the ground along <paramref name="n"/> with Coulomb friction on its substep motion.</summary>
        /// <param name="riseSpeed">How fast overlap it did not move into itself is resolved (m/s).</param>
        private static void Project(ref SoilParticle p, float pen, float3 n, float2 mu, float dt, float riseSpeed = RiseSpeed,
            float3 surface = default)
        {
            // Only the part of the overlap the grain moved into this substep becomes (inelastic) velocity; overlap from the
            // ground growing under it (absorbed grains raise the surface) or from being born inside is resolved silently —
            // and gently (RiseSpeed).
            var movedIn = math.max(0f, -math.dot(p.Position - p.Previous, n));
            var extra = pen - movedIn;
            if (extra > 0f)
            {
                var rise = math.min(extra, riseSpeed * dt);
                pen = movedIn + rise;
                p.Previous += n * rise;
            }

            p.Position += n * pen;
            p.Flags |= FlagContact;
            var disp = p.Position - p.Previous - surface * dt; // (against what it touches: a moving surface carries it)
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

        /// <summary>
        /// The rows of cells round a grain's own (dy, dz within <paramref name="reach"/>), nearest first: its own, the
        /// four beside it (the one under it first), then the corners. A crowded heap runs out a grain's budget
        /// (<see cref="MaxCandidates"/>) on what is farthest, never on what it lies on.
        /// </summary>
        private static int2 RowOf(int row, int reach)
        {
            var n = 0;
            for (var m = 0; m <= 2 * reach; m++)
            for (var dy = -math.min(m, reach); dy <= math.min(m, reach); dy++)
            {
                var rest = m - math.abs(dy);
                if (rest > reach) continue;
                if (n++ == row) return new int2(dy, -rest);
                if (rest != 0 && n++ == row) return new int2(dy, rest);
            }

            return int2.zero;
        }
        private static uint RowHash(int y, int z) => math.hash(new int2(y, z));
        private static int3 CellOf(float3 p) => (int3)math.floor(p / CellSize);

        // ------------------------------------------------------------------ jobs

        /// <summary>
        /// Wakes the sleeping grains that lay on a grain that has just gone. The ones lying on those wake in their turn, as
        /// what holds them up begins to sink (<see cref="FinishJob"/>): a heap comes down layer by layer onto the ground its
        /// bottom turns into, not all at once into a hole. Uses the spatial hash of the step's last substep.
        /// </summary>
        [BurstCompile]
        private struct WakeOnJob : IJob
        {
            public NativeArray<SoilParticle> Particles;
            /// <summary>Grains that went (position, radius).</summary>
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
            /// <summary>Where the grain's move ended clear of the ground, and its clearance there (see <see cref="_groundSeen"/>).</summary>
            [WriteOnly] public NativeArray<float4> GroundSeen;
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
            /// <summary>The step's first substep (it looks at the ground under the grains lying and going in: <see cref="Lying"/>).</summary>
            public bool First;
            /// <summary>
            /// Per grain: the ground a grain lying and going into the ground touches, looked at in the step's first substep
            /// (xyz its normal, w 1; 0 if it did not touch it). It lies where it lay and the ground does not change till the
            /// step ends: the later substeps take it from here.
            /// </summary>
            public NativeArray<float4> Lying;
            /// <summary>Per grain, this step: where a look found it clear of the ground as drawn, and by how much (see <see cref="_clearSeen"/>).</summary>
            public NativeArray<float4> ClearSeen;
            /// <summary>
            /// Out: the cell of the spatial hash each grain goes in once it has moved (−1: none — see <see cref="Touchable"/>),
            /// worked out here, in parallel, for <see cref="HashJob"/> to sort them by.
            /// </summary>
            [WriteOnly] public NativeArray<int> CellOfGrain;
            /// <summary>Out: 1 once a lump is to break (<see cref="_breaks"/>).</summary>
            [WriteOnly, NativeDisableParallelForRestriction] public NativeArray<int> Breaks;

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
                Move(i);
                var p = Particles[i];
                CellOfGrain[i] = Touchable(p) ? Hash(CellOf(p.Kind == Settle ? SettlingContact(p, SettlingRadius(p)) : p.Position)) : -1;
            }

            private void Move(int i)
            {
                GroundSeen[i] = new float4(float.NaN, 0f, 0f, 0f);
                if (First)
                {
                    Lying[i] = float4.zero;
                    ClearSeen[i] = new float4(float.NaN); // (the ground may have changed since the last step)
                }
                var p = Particles[i];
                if (p.Dead != 0) return;
                p.Age += Dt;
                if (p.Kind == Settle)
                {
                    if ((p.Flags & FlagLanded) != 0)
                    {
                        if (First)
                        {
                            p.Velocity = float3.zero; // (what it came down with is told for the step in which it did: Moved)
                            Mark(ref p);
                        }

                        if (p.Flat + p.Age >= SettleSeconds)
                        {
                            Give(ref p, 1f);
                            p.Dead = 1; // gone into the ground
                            Particles[i] = p;
                            return;
                        }

                        bool touches;
                        float3 under;
                        var seen = Lying[i];
                        if (!First && seen.w > 0f)
                        {
                            touches = true;
                            under = seen.xyz;
                        }
                        else
                        {
                            touches = Field.Touches(p.Position, p.Radius + 0.1f, out under);
                            if (First && touches) Lying[i] = new float4(under, 1f);
                        }

                        if (touches)
                        {
                            // Its ground goes into the grid as it goes flat: all of it by the time it is three quarters gone.
                            if (Last) Give(ref p, GiveOver > 0f ? (p.Flat + p.Age) / (SettleSeconds * GiveOver) : 1f);
                            // (The ground's normal under it is followed slowly: read anew every substep from ground that is
                            // changing — its own ground going into it — it swung about, and the pat with it.)
                            if ((p.Flags & FlagHasTo) == 0)
                                p.Normal = TurnToward(math.normalizesafe(p.Normal, new float3(0, 1, 0)), under, NormalTurn * Dt);
                            GoWithGround(ref p, Dt);
                            Particles[i] = p;
                            return;
                        }

                        // The ground it lay on has gone from under it (a bank slid, the heap's own fresh ground settled):
                        // it falls and goes into the ground where it lands — never in the air where the ground was. It
                        // falls from where it was drawn and as flat as it had gone, and goes on going flat from there: it
                        // is one going-into-the-ground, however often the ground moves under it. (It was drawn whole again
                        // where it had been, and began anew: the clods of a settling heap hopped and blinked.)
                        Draw(in p, 0f, 0f, out var drawn, out var drawnScale, out _, out _, out var shift);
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
                            p.DrawnNormal = FaceUp(ground);
                        }

                        p.DrawnTo = p.Position - math.normalizesafe(p.DrawnNormal, ground) * p.Radius;
                        p.Age = 0f;
                        p.Life = SettleSeconds;
                        Mark(ref p);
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
                        if (Last) Field.Penetration(p.Position, p.Radius + ContactSkin, out _, out p.AbsorbAt);
                    }

                    // Falling as a pat (it was going flat when the ground went from under it): drawn where it falls.
                    if (!landed && p.Flat > 0f) p.DrawnTo = p.Position - math.normalizesafe(p.DrawnNormal, new float3(0, 1, 0)) * p.Radius;
                    Particles[i] = p;
                    return;
                }

                p.Previous = p.Position;
                p.Flags &= unchecked((byte)~FlagContact);
                if (First)
                {
                    // Its way starts here, and that of the ground it lies on and goes into: between two steps it is drawn on it.
                    if (p.Kind != Spray || ((p.Flags & FlagLanded) == 0 && !FallsFlat(p))) p.DrawnTo = p.Position;
                    else if ((p.Flags & FlagLanded) != 0) Mark(ref p);
                }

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
                    if (Last) p.Flat = OnItsWay(float.MaxValue); // (into the intake it flies through whatever is in between)
                    Particles[i] = p;
                    return;
                }

                if ((p.Flags & FlagAsleep) != 0)
                {
                    Particles[i] = p;
                    return;
                }

                Physical:
                var lying = LiesStill(p, math.length(p.Velocity)); // (before gravity: what it moved by itself)
                var liquid = Field.InLiquid(p.Position);
                if (liquid && p.Pieces >= 2)
                {
                    p.Flags |= FlagBreak; // a lump of earth in water falls apart
                    Breaks[0] = 1;
                    p.Blow = float.MaxValue;
                }
                p.Velocity += new float3(0, liquid ? -2.5f : -9.81f, 0) * Dt;
                p.Velocity *= 1f - (liquid ? 6f : 0.15f) * Dt;

                // Swept move: never more than ~0.4 voxel between collision tests (blast ejecta at 30 m/s can't tunnel).
                var move = p.Velocity * Dt;
                var dist = math.length(move);
                var steps = math.clamp((int)math.ceil(dist / (Field.VoxelSize * 0.4f)), 1, 16);
                var stepMove = move / steps;
                var clearSeen = ClearSeen[i];
                var clearance = 0f;
                for (var k = 0; k < steps; k++)
                {
                    p.Position += stepMove;
                    var pen = Field.Penetration(p.Position, p.Radius, out var n, out var clear, ref clearSeen);
                    if (pen <= 0f)
                    {
                        if (k == steps - 1)
                        {
                            clearance = clear;
                            GroundSeen[i] = new float4(p.Position, clear);
                        }

                        continue;
                    }

                    Project(ref p, pen, n, Friction[math.min(p.Material, Friction.Length - 1)], Dt, lying ? 0f : RiseSpeed);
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
                            Breaks[0] = 1;
                            p.Blow = math.max(p.Blow, -vn);
                            p.Normal = n;
                        }

                        p.Spin *= 0.6f;
                    }

                    break;
                }

                ClearSeen[i] = clearSeen;
                if (p.Kind == Homing)
                {
                    // A piece heaved up touches no other grain and no body: its substep ends here, and its speed is told from the way it went, as every other
                    // grain's is (FinishJob). Left as gravity had made it, a piece that lay on the ground went on falling, 5 m/s after half a second, without
                    // getting anywhere: drawn on by that it was thrown four centimetres to and fro as frames were long or short, and it shot down when the ground
                    // was dug from under it.
                    p.Velocity = (p.Position - p.Previous) / Dt;
                    if (p.Bounce > 0f)
                    {
                        p.Velocity += p.Normal * p.Bounce;
                        p.Bounce = 0f;
                    }

                    if (Last) p.Flat = OnItsWay(clearance);
                }

                Particles[i] = p;
            }
        }

        /// <summary>
        /// Counting sort of mass grains into the spatial hash by the cells <see cref="PredictJob"/> worked out (one thread:
        /// each grain is read in parallel, before and after it).
        /// </summary>
        [BurstCompile]
        private unsafe struct HashJob : IJob
        {
            [ReadOnly] public NativeArray<int> CellOfGrain;
            public int Count;
            public NativeArray<int> CellStart, CellCount, Sorted, Hashed;

            public void Execute()
            {
                // (The counts were cleared alongside the grains' moves: ClearCountsJob.)
                var counts = (int*)NativeArrayUnsafeUtility.GetUnsafePtr(CellCount);
                var starts = (int*)NativeArrayUnsafeUtility.GetUnsafePtr(CellStart);
                var cells = (int*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(CellOfGrain);
                var sorted = (int*)NativeArrayUnsafeUtility.GetUnsafePtr(Sorted);
                for (var i = 0; i < Count; i++)
                {
                    var h = cells[i];
                    if (h >= 0) counts[h]++;
                }

                // Where each cell's grains end: four cells at a time (the running sum waited on every cell).
                var sum = 0;
                for (var c = 0; c < TableSize; c += 4)
                {
                    var n = *(int4*)(counts + c);
                    var inclusive = n + new int4(0, n.x, n.y, n.z);
                    inclusive += new int4(0, 0, inclusive.x, inclusive.y);
                    *(int4*)(starts + c) = sum + inclusive;
                    sum += inclusive.w;
                }

                starts[TableSize] = sum;
                // Each cell's grains in their order, put in from its end back: where it starts is left where it starts.
                for (var i = Count - 1; i >= 0; i--)
                {
                    var h = cells[i];
                    if (h >= 0) sorted[--starts[h]] = i;
                }

                Hashed[0] = sum;
            }
        }

        /// <summary>The hash's counts set to none, a part of the table each (before <see cref="HashJob"/> counts the grains).</summary>
        [BurstCompile]
        private unsafe struct ClearCountsJob : IJobParallelFor
        {
            public const int Part = 4096;
            [NativeDisableParallelForRestriction] public NativeArray<int> CellCount;

            public void Execute(int part) =>
                UnsafeUtility.MemClear((int*)NativeArrayUnsafeUtility.GetUnsafePtr(CellCount) + part * Part, Part * sizeof(int));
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
            public uint Info;   // 1 = asleep, 2 = lying still (asleep, or hardly moving), 4 = going into the ground; from the fourth bit on: Carried

            /// <summary>How fast a sleeping one was carried down in the last step (m/s), by what it lies on.</summary>
            public float Carried => (Info >> 3) * (1f / CarriedUnits);
            private const float CarriedUnits = 1 << 20;

            /// <summary>Slower than this (m/s), a grain is as good as lying still for what lands on it.</summary>
            public const float StillSpeed = 0.6f;

            public static NearGrain Of(in SoilParticle p, float still)
            {
                if (p.Kind == Settle)
                {
                    // Going into the ground: what lies on it lies on what is left of it (Info 4: it carries them down).
                    var r = SettlingRadius(p);
                    return new NearGrain { Position = SettlingContact(p, r), Radius = r, Move = float3.zero, Info = 4u };
                }

                var asleep = (p.Flags & FlagAsleep) != 0;
                var move = asleep ? float3.zero : p.Position - p.Previous;
                return new NearGrain
                {
                    Position = p.Position, Radius = p.Radius, Move = move,
                    Info = asleep ? 3u | (uint)(math.clamp(-p.Velocity.y, 0f, 2f) * CarriedUnits) << 3 : math.lengthsq(move) < still * still ? 2u : 0u,
                };
            }
        }

        /// <summary>Between two rounds of contacts: the grains have been moved, their neighbours' view of them is taken anew.</summary>
        [BurstCompile]
        private unsafe struct NearAgainJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<SoilParticle> Particles;
            [ReadOnly] public NativeArray<int> Sorted, Hashed;
            public NativeArray<NearGrain> Near;
            public float Dt;

            public void Execute(int slot)
            {
                if (slot >= Hashed[0]) return;
                var grains = (SoilParticle*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Particles);
                Near[slot] = NearGrain.Of(in grains[Sorted[slot]], NearGrain.StillSpeed * Dt);
            }
        }

        [BurstCompile]
        private unsafe struct ContactJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<SoilParticle> Particles;
            /// <summary>What each grain is moved by (in: what the round before moved it by, when <see cref="Again"/>).</summary>
            public NativeArray<float3> Delta;
            [WriteOnly] public NativeArray<float3> Stab;
            [NativeDisableParallelForRestriction] public NativeArray<byte> Wake;
            [WriteOnly] public NativeArray<float> Hit;
            [ReadOnly] public NativeArray<int> CellStart, Sorted;
            [ReadOnly] public NativeArray<NearGrain> Near;
            [ReadOnly] public NativeArray<float2> Friction;
            [ReadOnly] public NativeArray<float> BreakSpeed;
            public float Dt;
            /// <summary><see cref="StackShare"/>.</summary>
            public float Stack;
            [ReadOnly] public NativeArray<int2> Rows;
            /// <summary>
            /// A round after the first: only grains the round before found touching others take part. (One touching nothing
            /// then — in flight, mostly — is left where it is: the next substep looks at it again.)
            /// </summary>
            public bool Again;
            /// <summary>In a round after the first: the least move the round before made, as a share of the grain's radius,
            /// for it to be looked at again (see <see cref="Iterations"/>).</summary>
            public float AgainMin;

            [Unity.Burst.CompilerServices.SkipLocalsInit] // (what it gathers is read only as far as it was written)
            public void Execute(int i)
            {
                ref readonly var p = ref ((SoilParticle*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Particles))[i];
                var moved = Delta[i];
                var touched = !Again || (math.any(moved != 0f) && math.lengthsq(moved) >= AgainMin * AgainMin * p.Radius * p.Radius);
                Delta[i] = float3.zero;
                Stab[i] = float3.zero;
                Hit[i] = 0f;
                if (!touched) return;
                var hit = 0f;
                var breakMove = p.Pieces >= 2 ? BreakSpeed[math.min(p.Material, BreakSpeed.Length - 1)] * Dt : float.MaxValue;
                if (p.Kind != Mass || p.Dead != 0 || (p.Flags & (FlagAsleep | FlagNoContacts)) != 0) return;
                // Clods are irregular and interlock; smooth spheres with plain Coulomb friction (and no rolling resistance)
                // would spread into a puddle. Grain-on-grain friction is boosted so heaps stand near the angle of repose.
                var mu = Friction[math.min(p.Material, Friction.Length - 1)];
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
                var rows = (2 * reach + 1) * (2 * reach + 1);
                var rowAt = (int2*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Rows) + (reach == 1 ? 0 : 9);
                var touching = stackalloc int[MaxCandidates + 4];
                var lane = new int4(0, 1, 2, 3);
                for (var row = 0; row < rows && budget > 0; row++)
                for (int cellsLeft = 2 * reach + 1, h = Hash(c0 + new int3(-reach, rowAt[row].x, rowAt[row].y)); cellsLeft > 0; h = 0)
                {
                    // The row's cells are one run of the table (two, where the row wraps round the table's end).
                    var run = math.min(cellsLeft, TableSize - h);
                    cellsLeft -= run;
                    var start = starts[h];
                    var n = math.min(starts[h + run] - start, budget); // (where the run's last cell's grains end)
                    budget -= n;
                    // Those of the run it touches, in their order, without a branch on each (one in ten or so of those
                    // round a grain in a heap touches it: guessing which was what the search cost).
                    // Four at a time (their positions and radii side by side); the sums are the ones the test below makes of
                    // each, as it made them: what passes is what passed.
                    var m = 0;
                    for (var k = 0; k < n; k += 4)
                    {
                        var at = start + k;
                        var four = math.transpose(new float4x4(
                            *(float4*)(near + at), *(float4*)(near + at + 1), *(float4*)(near + at + 2), *(float4*)(near + at + 3)));
                        var dx = p.Position.x - four.c0;
                        var dy = p.Position.y - four.c1;
                        var dz = p.Position.z - four.c2;
                        var rr4 = p.Radius + four.c3;
                        var d24 = dx * dx + dy * dy + dz * dz;
                        var near4 = (d24 < rr4 * rr4) & (d24 >= 1e-12f) & (lane < n - k);
                            touching[m] = at;
                        m += math.select(0, 1, near4.x);
                        touching[m] = at + 1;
                        m += math.select(0, 1, near4.y);
                        touching[m] = at + 2;
                        m += math.select(0, 1, near4.z);
                        touching[m] = at + 3;
                        m += math.select(0, 1, near4.w);
                    }

                    for (var t = 0; t < m; t++)
                    {
                        var slot = touching[t];
                        ref readonly var q = ref near[slot];
                        var d = p.Position - q.Position;
                        var rr = p.Radius + q.Radius;
                        var d2 = math.lengthsq(d);
                        var j = sorted[slot]; // (itself is passed over by the distance)
                        if (j == i) continue;
                        var dist = math.sqrt(d2);
                        var normal = d / dist;
                        var pen = rr - dist;
                        var qAsleep = (q.Info & 1u) != 0;
                        var qFixed = (q.Info & 5u) != 0; // asleep, or going into the ground: it does not give way
                        // The grain on top gives way: a pile's weight rests on what is under it. (Split evenly, a pile sank
                        // into itself — its clods lay into each other by half their size, and a heap of them looked a third
                        // of the ground it carried; going into the ground it grew to three times the heap that was seen.)
                        var share = qFixed ? 1f : math.saturate(0.5f + normal.y * Stack);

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
                        // (Sticking, or sliding by what the friction lets it; nothing for no tangential motion. Chosen,
                        // not branched on: which of them it is has no pattern from one contact to the next.)
                        var slip = math.select(1f, math.min(mu.y * pen / tl, 1f), tl >= mu.x * pen);
                        fric -= tangent * (share * math.select(0f, slip, tl > 1e-7f));

                        // A grain hitting a sleeping pile fast wakes it (benign race: everyone writes 1).
                        if (qAsleep && math.lengthsq(rel) > 1.2f * 1.2f * Dt * Dt) Wake[j] = 1;
                        // The average is over the contacts that move this grain: one lying on it does not, and counted, it
                        // watered down what the grains under it ask for (a pile sank into itself).
                        if (share > 0f) count++;
                    }
                }

                // Normal corrections are averaged (Jacobi, SOR 1.5); friction is the mean of what each contact asks for —
                // diluting it by the contact count too would let every heap creep flat.
                if (count > 0)
                {
                    var k = math.min(1f, ContactRelax / count);
                    Delta[i] = corr * k + fric / math.max(1, count);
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
            [WriteOnly, NativeDisableParallelForRestriction] public NativeArray<int> Breaks;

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
                    Breaks[0] = 1;
                    p.Blow = math.max(p.Blow, Hit[i]);
                }
                Particles[i] = p;
            }
        }

        [BurstCompile]
        private unsafe struct FinishJob : IJobParallelFor
        {
            public NativeArray<SoilParticle> Particles;
            [WriteOnly, NativeDisableParallelForRestriction] public NativeArray<int> Breaks;
            public NativeArray<byte> Wake;
            public DensityField Field;
            [ReadOnly] public NativeArray<float2> Friction;
            [ReadOnly] public NativeArray<int> CellStart, Sorted;
            [ReadOnly] public NativeArray<NearGrain> Near;
            public Capsule Capsule;
            [ReadOnly] public NativeArray<Solid> Solids;
            public int SolidCount;
            public float Dt;
            /// <summary>The whole step's length (s): sleeping grains are looked at once a step, on its last substep.</summary>
            public float StepDt;
            /// <summary>Seconds the step before this one took (0: there was none).</summary>
            public float BeforeDt;
            /// <summary>Where each grain's move ended clear of the ground, and its clearance there (see <see cref="_groundSeen"/>).</summary>
            [ReadOnly] public NativeArray<float4> GroundSeen;
            /// <summary>Per grain, this step: where a look found it clear of the ground as drawn, and by how much (see <see cref="_clearSeen"/>).</summary>
            public NativeArray<float4> ClearSeen;
            public bool Last;
            public NativeQueue<int>.ParallelWriter Absorb;
            [ReadOnly] public NativeArray<int2> Rows;

            /// <summary>How deep the grain is in the deepest solid box it is in (m), and the way out of it; 0 if in none.</summary>
            private float InSolid(float3 position, float radius, out float3 n) => InSolid(position, radius, out n, out _);

            /// <summary>
            /// <see cref="InSolid(float3, float, out float3)"/>, and how fast what it touches moves (m/s): the box's
            /// <see cref="SolidBox.Surface"/> if it is on its top, else nothing.
            /// </summary>
            private float InSolid(float3 position, float radius, out float3 n, out float3 surface)
            {
                n = default;
                surface = default;
                var deepest = 0f;
                for (var b = 0; b < SolidCount; b++)
                {
                    var s = Solids[b];
                    if (math.any(position < s.Min) || math.any(position > s.Max)) continue;
                    var pen = s.Box.Penetration(position, radius, out var bn);
                    if (pen <= deepest) continue;
                    deepest = pen;
                    n = bn;
                    surface = math.dot(bn, math.mul(s.Box.Rotation, new float3(0f, 1f, 0f))) > 0.5f ? s.Box.Surface : default;
                }

                return deepest;
            }

            /// <summary>Whether a solid box holds the grain up: it lies on one (the box's face under it looks up).</summary>
            private bool OnSolid(float3 position, float radius)
            {
                for (var b = 0; b < SolidCount; b++)
                {
                    var s = Solids[b];
                    if (math.any(position < s.Min) || math.any(position > s.Max)) continue;
                    if (s.Box.Penetration(position, radius, out var n) > 0f && n.y > 0.5f) return true;
                }

                return false;
            }

            /// <summary>Whether the grain lies on the top of a solid box that moves (<see cref="SolidBox.Surface"/>).</summary>
            private bool OnMovingSolid(float3 position, float radius)
            {
                for (var b = 0; b < SolidCount; b++)
                {
                    var s = Solids[b];
                    if (math.all(s.Box.Surface == 0f) || math.any(position < s.Min) || math.any(position > s.Max)) continue;
                    if (s.Box.Penetration(position, radius, out var n) > 0f && math.dot(n, math.mul(s.Box.Rotation, new float3(0f, 1f, 0f))) > 0.5f)
                        return true;
                }

                return false;
            }

            /// <summary>Whether a solid box lies under the grain (straight down, within <paramref name="reach"/> m).</summary>
            private bool OverSolid(float3 position, float reach)
            {
                for (var b = 0; b < SolidCount; b++)
                {
                    var s = Solids[b];
                    if (position.x < s.Min.x || position.x > s.Max.x || position.z < s.Min.z || position.z > s.Max.z || position.y < s.Min.y) continue;
                    if (s.Box.Under(position, reach)) return true;
                }

                return false;
            }

            /// <summary>
            /// What a grain lying on other grains rests on: the height of its centre (m) where it would touch the highest of
            /// those under it (each with its centre below the contact's level by a fifth of their distance or more, within
            /// <see cref="SupportSkin"/>) — grains lying still, and grains going into the ground or sinking slowly with what
            /// lies on them. <see cref="float.MinValue"/> if nothing under it holds it up — one on the move holds nothing
            /// up, what lies on it goes with it. The first one found at <paramref name="enough"/> or higher is answered at
            /// once (high enough to hold it where it lies).
            /// </summary>
            /// <param name="carried">How fast that one was itself carried down in the last step (m/s).</param>
            private float RestOn(int i, in SoilParticle p, float enough, out float carried)
            {
                carried = 0f;
                var reach = math.clamp((int)math.ceil((p.Radius + MaxRadius + SupportSkin) / CellSize - 0.5f), 1, 2);
                var c0 = CellOf(p.Position);
                var near = (NearGrain*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Near);
                var sorted = (int*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Sorted);
                var starts = (int*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(CellStart);
                var budget = MaxCandidates;
                var rows = (2 * reach + 1) * (2 * reach + 1);
                var rowAt = (int2*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Rows) + (reach == 1 ? 0 : 9);
                var rest = float.MinValue;
                for (var row = 0; row < rows && budget > 0; row++)
                for (int cellsLeft = rowAt[row].x > 0 ? 0 : 2 * reach + 1, // (what holds it up is not above it)
                     h = Hash(c0 + new int3(-reach, rowAt[row].x, rowAt[row].y)); cellsLeft > 0; h = 0)
                {
                    var run = math.min(cellsLeft, TableSize - h);
                    cellsLeft -= run;
                    var start = starts[h];
                    var n = math.min(starts[h + run] - start, budget); // (where the run's last cell's grains end)
                    budget -= n;
                    for (var k = 0; k < n; k++)
                    {
                        if (sorted[start + k] == i) continue;
                        ref readonly var q = ref near[start + k];
                        if ((q.Info & 6u) == 0) continue; // on the move (2: lying still or sinking slowly; 4: going into the ground)
                        var d = p.Position - q.Position;
                        var rr = p.Radius + q.Radius;
                        var d2 = math.lengthsq(d);
                        if (d2 > (rr + SupportSkin) * (rr + SupportSkin) || d.y < 0.2f * math.sqrt(d2)) continue;
                        var height = q.Position.y + math.sqrt(math.max(0f, rr * rr - math.lengthsq(d.xz)));
                        if (height <= rest) continue;
                        rest = height;
                        carried = q.Carried;
                        if (rest >= enough) return rest; // (held where it lies: what else is under it does not matter)
                    }
                }

                return rest;
            }

            /// <summary>
            /// The ground has grown into a clod lying still by <paramref name="grown"/> (m) — deep enough to swallow it,
            /// where its ground has room (<see cref="DensityField.Roofed"/>).
            /// </summary>
            private bool Swallowed(in SoilParticle p, float grown) =>
                p.Kind == Mass && p.Age >= SwallowAge && grown > SwallowDepth * p.Radius && !Field.Roofed(p.Position, p.Units);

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
                if (asleep && SolidCount > 0 && (InSolid(p.Position, p.Radius - SolidSkin, out _) > 0f || OnMovingSolid(p.Position, p.Radius + TouchSkin)))
                {
                    // A box came at it (laid over it, moved into it): it wakes and is pushed out (below). Or the top it lies
                    // on moves (a belt started): it rides it.
                    p.Flags &= unchecked((byte)~FlagAsleep);
                    p.Rest = 0f;
                    asleep = false;
                }

                // The robot is a body: grains are pushed out of its capsule. Only what it walks into is shoved — the push as
                // velocity, kicked up a little, woken, a lump broken up; what comes down on it or leans on it (ejecta on its
                // head, clods rolling against its feet) touches it as it would the ground — smooth metal — and rolls off.
                // (Every grain touching it was shoved and kicked up every substep and never counted as touching anything:
                // one that came down on it after a blast hopped in front of the camera, spinning, until its time was up.)
                var cp = Capsule.Penetration(p.Position, p.Radius, out var cn);
                if (cp > 0f)
                {
                    if (math.dot(Capsule.Move, cn) > CapsuleShove * Dt)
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
                            Breaks[0] = 1;
                            p.Blow = float.MaxValue;
                        }
                    }
                    else if (!asleep)
                    {
                        // (Out of it at once — a body, not ground growing — and carried along by it as it moves.)
                        Project(ref p, cp, Capsule.Shed(p.Position, cn, p.Seed), new float2(CapsuleFriction, CapsuleFriction), Dt, float.MaxValue,
                            Capsule.Move / Dt);
                    }
                    else
                    {
                        p.Position += cn * cp; // asleep against it (at its feet, on the ground): out of it, quietly
                        p.Previous = p.Position;
                    }
                }

                if (asleep)
                {
                    p.Slept += Dt;
                    p.Previous = p.Position;
                    if (Last && p.Kind == Mass)
                    {
                        // Nothing holds a sleeping grain up but what is under it. When the ground goes from under it (dug,
                        // slid away) or the grains it lay on go (rolling off), it wakes at once and comes down — it does not
                        // hang there until it has slept its time out. The grains it lies on going into the ground (or
                        // settling) carry it down with them as it sleeps: it comes down onto them as they go, smoothly, the
                        // heap over them layer by layer — not woken and dropped, and woken again, all the way down.
                        var depth = Field.Penetration(p.Position, p.Radius, out _, out var gap, out var look);
                        var onGround = depth > 0f || gap < TouchSkin;
                        var sank = -p.Velocity.y; // (how fast it was carried in the step before)
                        p.Velocity = float3.zero;
                        p.Flat = OnItsWay(0f);
                        if (!onGround)
                        {
                            var rest = RestOn(i, p, p.Position.y - math.max(p.Rest, 0f) - 1e-4f, out var carried);
                            var onSolid = SolidCount > 0 && OnSolid(p.Position, p.Radius + TouchSkin);
                            if (rest == float.MinValue && !onSolid)
                            {
                                p.Flags &= unchecked((byte)~FlagAsleep);
                                p.Rest = 0f;
                                Particles[i] = p;
                                return;
                            }

                            if (!onSolid)
                            {
                                // It keeps the distance to what it lies on that it fell asleep at (a hair over it, or
                                // touching): it comes down only as that goes down — never dropped onto it in a jerk.
                                // (Rest, unused while it sleeps, holds that distance; it is −1 until first looked at.)
                                var over = p.Position.y - rest;
                                if (p.Rest < 0f) p.Rest = math.max(over, 0f);
                                if (over > p.Rest + 1e-4f)
                                {
                                    // What sleeps under it and is carried itself goes down in this very step too, by nobody
                                    // knows yet how much: it is where the step before left it. So this one goes on at the
                                    // speed that one went then (Velocity, unused while it sleeps, holds it), and makes up
                                    // softly for what is between them besides. (By all of it, each step went as far as the
                                    // one before was long: in uneven frames the clods of a heap coming down went by jerks,
                                    // from the second layer up.)
                                    var down = carried > 0f
                                        ? math.max(carried * StepDt + (over - p.Rest - carried * BeforeDt) * (1f - math.exp(-StepDt / CarrySeconds)), 0f)
                                        : over - p.Rest;
                                    var capped = down > CarrySpeedMax * StepDt;
                                    if (capped) down = CarrySpeedMax * StepDt;
                                    p.Position.y -= down;
                                    p.Previous = p.Position;
                                    p.Velocity.y = -down / StepDt;
                                    // (Drawn later than this step's end it goes on as it went in this one and the one before, where there is room: Moved.)
                                    var room = gap - down - TouchSkin;
                                    if (capped) room = math.min(room, over - p.Rest - down);
                                    p.Flat = OnItsWay(math.max(math.min(math.min(sank, -p.Velocity.y), room * 60f), 0f));
                                }
                            }
                        }

                        // Bottom-up: a grain gives its ground back only where it lies on the ground itself. One lying on
                        // other grains waits for them to go, then comes down. (Handing over wherever it slept left grains
                        // shrinking in the air.)
                        // A clod whose ground has no room under a solid box lying over or beside it (VoxelGrid.SetSolids)
                        // stays a clod: it leans on the box until the box goes.
                        // (How deep the ground grew into it is read only where it touches the ground at all.)
                        if (onGround && p.Age >= SwallowAge && Swallowed(p, depth))
                        {
                            Absorb.Enqueue(i); // the ground grew into it as it slept
                        }
                        else if (p.Slept >= p.AbsorbAt && !Field.Roofed(p.Position, p.Units))
                        {
                            // (Not at the end of its time over a solid box: its ground would go into the ground under the
                            // box, into the box — a belt it lay on was lifted off by the ground growing under it.)
                            if (Field.Touches(p.Position, p.Radius + TouchSkin, out _, look)
                                || (p.Age >= p.Life + 3f && !(SolidCount > 0 && OverSolid(p.Position, 4f))))
                            {
                                Absorb.Enqueue(i);
                            }
                            else if (onGround && p.Slept > p.AbsorbAt + 0.5f)
                            {
                                // Held up by ground that is not quite there (a part-filled cell): it will not come down by
                                // itself. It hands over; what is drawn of it then falls to the real surface.
                                Absorb.Enqueue(i);
                            }
                        }
                    }

                    Particles[i] = p;
                    return;
                }

                // Final projection out of the ground with Coulomb friction on this substep's displacement. (Not moved since
                // its move ended clear of the ground — by nothing it touched, by no body — it is where the ground was looked
                // at: the answer is the one given there. Most grains in flight.)
                float pen, clearance;
                float3 n;
                var seen = GroundSeen[i];
                if (math.all(seen.xyz == p.Position))
                {
                    pen = 0f;
                    n = new float3(0f, 1f, 0f);
                    clearance = seen.w;
                }
                else
                {
                    var clearSeen = ClearSeen[i];
                    pen = Field.Penetration(p.Position, p.Radius, out n, out clearance, ref clearSeen);
                    ClearSeen[i] = clearSeen;
                }
                var swallowed = false;
                if (pen > 0f)
                {
                    // The ground growing into a clod that lies still on it (the heap's own ground going in round it, loose
                    // ground sliding onto it, the drawn ground easing up) does not lift it: it swallows it — the clod goes
                    // into the ground where it lies, bottom-up. (It was lifted out gently, by as much as the ground grew —
                    // up to its own size as a heap went in round it — and came back down as it went in itself: the clods
                    // at the foot of a settling heap rose and sank all the while the heap went in.)
                    var lying = LiesStill(p, math.length(p.Position - p.Previous) / Dt);
                    var grown = pen - math.max(0f, -math.dot(p.Position - p.Previous, n));
                    Project(ref p, pen, n, Friction[math.min(p.Material, Friction.Length - 1)], Dt, lying ? 0f : RiseSpeed);
                    swallowed = lying && Swallowed(p, grown);
                }

                // And out of the solid boxes, like out of the ground: it lands on one, lies on it, slides and rolls off it.
                if (SolidCount > 0)
                {
                    var sp = InSolid(p.Position, p.Radius, out var sn, out var carry);
                    if (sp > 0f) Project(ref p, sp, sn, Friction[math.min(p.Material, Friction.Length - 1)], Dt, SolidPushSpeed, carry);
                }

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
                // (Out of the ground and out of the boxes it is where it was when the ground was looked at: moved, it touches.)
                var contact = (p.Flags & FlagContact) != 0 || clearance < ContactSkin;
                if (Last && FallsFlat(p)) p.AbsorbAt = pen > 0f ? 0f : clearance;
                else if (Last && (p.Flags & FlagLanded) == 0) p.Flat = OnItsWay(pen > 0f ? 0f : clearance); // (one that lies: how flat it was when it came down)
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
                        // (One that had begun to go flat goes on from there, along the normal it is drawn along: it turns to the new ground slowly.)
                        var gone = GoneFlat(p);
                        p.Flags |= FlagLanded;
                        p.Life = p.Age + SettleSeconds - gone;
                        if (gone <= 0f) p.DrawnNormal = FaceUp(math.normalizesafe(p.Normal, new float3(0, 1, 0)));
                        p.DrawnTo = p.Position - math.normalizesafe(p.DrawnNormal, new float3(0, 1, 0)) * p.Radius;
                        Mark(ref p);
                        landed = true;
                    }

                    if (landed && !contact && Field.Penetration(p.Position, p.Radius + 0.12f, out _) <= 0f)
                    {
                        // What it lay on has gone: a crumb in flight again, from where it was drawn and as flat as it had gone, and drawn away only
                        // once it has come down anew. (It was drawn whole again: crumbs nearly gone were back at every scoop.)
                        Draw(in p, 0f, 0f, out var drawn, out var drawnScale, out _, out _, out var shift);
                        p.Flat = math.clamp(GoneFlat(p), 1e-4f, 0.999f);
                        p.Flags &= unchecked((byte)~(FlagLanded | FlagHasTo));
                        p.Position = drawn - GoingOffset(p, drawnScale, shift, p.Flat);
                        p.Previous = p.Position;
                        p.Life = p.Age + 0.5f;
                        landed = false;
                    }

                    if (landed)
                    {
                        GoWithGround(ref p, Dt); // (as a settling grain does)
                        if (p.Age >= p.Life) p.Dead = 1;
                    }
                    else if (FallsFlat(p))
                    {
                        p.DrawnTo = p.Position - math.normalizesafe(p.DrawnNormal, new float3(0, 1, 0)) * p.Radius; // (drawn where it falls)
                    }
                }
                else if (Last && swallowed)
                {
                    Absorb.Enqueue(i);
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
                    p.Rest = -1f; // (asleep: how far over what it lies on it keeps — not looked at yet)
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
            public float UnitVolume, LumpMaxRadius, Packing;
            public float2 AbsorbDelay;
            /// <summary>The host's lump shapes broken into pieces (<see cref="SetFracture"/>); classes 0: none.</summary>
            [ReadOnly] public NativeArray<FracturePiece> Fracture;
            public int FractureClasses, FractureShapes, FractureNodes;

            private float RadiusFor(int units) => math.min(LumpMaxRadius, math.pow(units * UnitVolume * Packing * 3f / (4f * math.PI), 1f / 3f));

            /// <summary>How many pieces at the bottom of the tree are under piece <paramref name="k"/>.</summary>
            private int Leaves(int k)
            {
                var bottom = 31 - math.lzcnt(FractureNodes + 1) - 1; // the tree's depth
                var depth = 31 - math.lzcnt(k + 1);
                return 1 << math.max(0, bottom - depth);
            }

            /// <summary>
            /// Breaks lump <paramref name="i"/> into its own pieces, if its shape has them: from the piece it is, the
            /// biggest of the pieces breaks in two until there are <paramref name="parts"/> (or none breaks further). Each
            /// piece starts where it lay in the lump — as the lump was drawn, turned as it was, the same look — with its
            /// share of the lump's ground to the unit, and flies off from the lump's middle. False: no pieces (it breaks
            /// the old way).
            /// </summary>
            private bool BreakIntoPieces(SoilParticle* grains, int i, ref int n, in SoilParticle parent, int parts, float3 ground,
                bool fromGround, float burst)
            {
                var cls = parent.Variant & ClassMask;
                var node = parent.Variant >> ClassBits;
                if ((FractureClasses & (1 << cls)) == 0 || node >= FractureNodes || 2 * node + 2 >= FractureNodes) return false;
                var at = (cls * FractureShapes + parent.Seed % FractureShapes) * FractureNodes;
                var chosen = stackalloc int[16];
                var count = 1;
                chosen[0] = node;
                while (count < math.min(parts, 16))
                {
                    var pick = -1;
                    var biggest = 0f;
                    for (var c = 0; c < count; c++)
                    {
                        var k = chosen[c];
                        if (2 * k + 2 >= FractureNodes || Fracture[at + 2 * k + 1].Share <= 0f || Fracture[at + 2 * k + 2].Share <= 0f) continue;
                        var share = Fracture[at + k].Share;
                        if (share <= biggest) continue;
                        biggest = share;
                        pick = c;
                    }

                    if (pick < 0) break;
                    var split = chosen[pick];
                    chosen[pick] = 2 * split + 1;
                    chosen[count++] = 2 * split + 2;
                }

                if (count < 2 || n + count - 1 > Capacity) return false;
                var whole = Fracture[at + node];
                var total = 0f;
                for (var c = 0; c < count; c++) total += Fracture[at + chosen[c]].Share;
                var f = SizeFactor(parent.Seed);
                // The lump's mesh space as drawn: its own piece's mesh is the whole's, less its centre, grown by 1/∛share.
                var wholeScale = parent.Radius * DrawScale * f / math.pow(math.max(whole.Share, 1e-4f), 1f / 3f);
                var drawn = parent.Position - new float3(0f, SitDown(f, parent.Radius), 0f);
                var unitsLeft = (int)parent.Units;
                for (var c = 0; c < count; c++)
                {
                    var k = chosen[c];
                    var piece = Fracture[at + k];
                    var child = parent;
                    var r = new Unity.Mathematics.Random(math.hash(new uint3(parent.Seed, (uint)k, parent.Units)) | 1u);
                    var units = c == count - 1 ? unitsLeft : math.clamp((int)math.round(parent.Units * piece.Share / math.max(total, 1e-6f)), 0, unitsLeft);
                    unitsLeft -= units;
                    child.Units = (ushort)units;
                    child.Radius = parent.Radius * math.pow(math.max(piece.Share / math.max(whole.Share, 1e-6f), 1e-4f), 1f / 3f);
                    // It breaks on into its own pieces — never into crumbs smaller than a grain (no specks that blink: a
                    // piece too small to break stays whole, as agxTerrain keeps its particles above a least size). A
                    // bottom piece too big to lie among the grains still breaks — the old way, into grains.
                    var further = math.min(Leaves(k), units / UnitsPerGrain);
                    child.Pieces = (byte)(further >= 2 ? further : child.Radius > MaxRadius ? math.max(2, units / UnitsPerGrain) : 0);
                    child.Variant = (byte)(cls | (k << ClassBits));
                    var offset = math.rotate(parent.Rotation, (piece.Centre - whole.Centre) * wholeScale);
                    child.Position = drawn + offset + new float3(0f, SitDown(f, child.Radius), 0f);
                    child.Previous = child.Position;
                    var dir = math.normalizesafe(offset, new float3(0, 1, 0));
                    if (fromGround)
                    {
                        // Broken on the ground, its pieces fall apart along it — away from the middle, a little up —
                        // never straight up off one another (a top half flung up only came down on the bottom one).
                        var side = dir - math.dot(dir, ground) * ground;
                        if (math.lengthsq(side) < 0.04f)
                        {
                            var any = r.NextFloat3Direction();
                            side = any - math.dot(any, ground) * ground;
                        }

                        dir = math.normalizesafe(math.normalizesafe(side) + ground * 0.35f, ground);
                    }

                    child.Velocity = parent.Velocity + dir * (burst * r.NextFloat(0.5f, 1f));
                    child.Spin = parent.Spin * 0.5f + r.NextFloat3Direction() * r.NextFloat(1f, 4f);
                    child.Flags = (byte)((child.Pieces >= 2 && child.Radius > MaxRadius ? FlagNoContacts : 0) | (parent.Flags & FlagCoated));
                    child.AbsorbAt = math.lerp(AbsorbDelay.x, AbsorbDelay.y, r.NextFloat());
                    child.Rest = 0f;
                    child.Slept = 0f;
                    child.Bounce = 0f;
                    if (c == 0) grains[i] = child;
                    else grains[n++] = child;
                }

                return true;
            }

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
                    // Its own pieces, where it lay — if the host broke its shape (SetFracture).
                    if (FractureClasses != 0 && BreakIntoPieces(grains, i, ref n, parent, parts, ground, fromGround, burst)) continue;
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
            [WriteOnly, NativeDisableParallelForRestriction] public NativeArray<GrainInstance> Instances;
            /// <summary>The first grain told.</summary>
            public int From;
            /// <summary>Grains in flight are drawn so far on (s; back, less than 0): see <see cref="EndStep"/>. And one over the time of a substep.</summary>
            public float Ahead, PerSecond;
            /// <summary>The substeps the last step had before its last one.</summary>
            public int Earlier;

            public void Execute(int k)
            {
                {
                    var i = From + k;
                    ref readonly var p = ref ((SoilParticle*)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(Particles))[i];
                    Draw(in p, Ahead, PerSecond > 0f ? (Earlier + 1) / PerSecond : 0f, out var position, out var scale, out var wet, out var melt, out _);
                    var rotation = p.Rotation;
                    if (Ahead != 0f)
                    {
                        position += Moved(in p, Ahead, PerSecond, Earlier);
                        rotation = Turned(in p, Ahead);
                    }

                    position += InGroundStill(in p, Ahead);
                    var h = math.f32tof16(rotation.value);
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
