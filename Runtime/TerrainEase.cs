using System;
using System.Collections.Generic;
using Unity.Collections;
using Unity.Mathematics;
using UnityEngine;

namespace Loam
{
    /// <summary>
    /// The drawn terrain moves to a new shape over a moment instead of jumping there. A rebuilt chunk's vertices carry
    /// where their cell's vertex was drawn until then and when it left (<see cref="SurfaceNetsJob"/>, vertex stream 1); the
    /// terrain shader (a host's own: it must ease over the same seconds) draws each on the way: it closes the
    /// distance left by the same share every instant, so a chunk rebuilt again mid-way (ground changing every frame as a
    /// heap goes into it) carries on smoothly from where it is drawn.
    /// </summary>
    public static class TerrainEase
    {
        /// <summary>Time for the distance left to shrink e-fold (s): two thirds of the way in this long, 95 % in three times it.</summary>
        public const float Seconds = 0.12f;
        /// <summary>
        /// The same for a vertex's look (how loose its ground is, the layers' mix, the lighting normal), but slower: its
        /// e-fold time (s). A rebuild re-weighs these too, and a colour that follows every rebuild at once flickers.
        /// </summary>
        public const float LookSeconds = 0.35f;
        /// <summary>A start time that means "arrived long ago": drawn where it is.</summary>
        public const float LongAgo = -1e6f;
        /// <summary>The ease clock runs this far ahead of the level's time, so a mesh without the easing stream (start 0 or 1) reads as arrived.</summary>
        public const float ClockOffset = 100f;

        /// <summary>The ease clock now: what the mesher stamps vertices with and the shader reads (the host sets it as a global).</summary>
        public static float Clock => Time.timeSinceLevelLoad + ClockOffset;

        /// <summary>Cells a chunk's history holds: its own (the ring of cells before them belongs to its neighbours).</summary>
        public static int Cells(int chunkSize) => chunkSize * chunkSize * chunkSize;

        /// <summary>How much of the way is still to go, <paramref name="elapsed"/> seconds after leaving (1 → 0).</summary>
        public static float Left(float elapsed) => math.exp(-math.max(elapsed, 0f) / Seconds);

        /// <summary>Where a vertex is drawn at <paramref name="now"/>, on its way from <paramref name="from"/> (xyz, left at w) to <paramref name="to"/>.</summary>
        public static float3 Drawn(float4 from, float3 to, float now) => math.lerp(to, from.xyz, Left(now - from.w));

        // Two skins are drawn for a moment when a face comes or goes: the ground as it was, on its way under the ground as it is now, and that. What is seen is whichever is in front —
        // and what belongs to one of them alone stands back from whoever looks at it (in a shadow pass from the light): what has just come so far that nothing of it is seen
        // yet, what goes further and further until nothing of it is seen any more. So neither a face that comes nor one that is left out at last changes the picture in that very
        // frame, wherever the one runs straight and the other bends. The length of a vertex's normal says which it is and since when: 1 — of both; its time — it went then; 1 over it — it came then.

        /// <summary>How long (s) a face that is no more is drawn on.</summary>
        public const float GoneSeconds = Seconds * 5f;
        /// <summary>How long (s) a face that came stands back.</summary>
        public const float CameSeconds = 0.2f;

        public static float3 Went(float3 normal, float when) => math.normalizesafe(normal, new float3(0f, 1f, 0f)) * when;
        public static float3 Came(float3 normal, float when) => math.normalizesafe(normal, new float3(0f, 1f, 0f)) / when;
        /// <summary>When the face went that a vertex with this normal is of; 0: it is there.</summary>
        public static float WentAt(float3 normal)
        {
            var l = math.lengthsq(normal);
            return l > 4f ? math.sqrt(l) : 0f;
        }

        /// <summary>When it came, if it is not long ago by <paramref name="now"/>; 0: it is.</summary>
        public static float CameAt(float3 normal, float now)
        {
            var l = math.lengthsq(normal);
            var when = l < 0.25f ? math.rsqrt(math.max(l, 1e-20f)) : 0f;
            return now - when < CameSeconds ? when : 0f;
        }

        /// <summary>How far on (0..1) it is on its way out of sight, or how far from having arrived.</summary>
        public static float Phase(float3 normal, float now)
        {
            float went = WentAt(normal), came = CameAt(normal, now);
            return math.saturate(went > 0f ? (now - went) / GoneSeconds : came > 0f ? 1f - (now - came) / CameSeconds : 0f);
        }

        /// <summary>… and how far (m) it stands back for that (the shader does the same).</summary>
        public static float StandsBack(float phase) => phase * phase * phase / (1.01f - phase * phase);

        /// <summary>How much of a look's change is still to come, <paramref name="elapsed"/> seconds after it began (1 → 0).</summary>
        public static float LookLeft(float elapsed) => math.exp(-math.max(elapsed, 0f) / LookSeconds);

        /// <summary>The look a vertex is drawn with at <paramref name="now"/>, on its way from one to another since <paramref name="start"/>.</summary>
        public static TerrainLook Drawn(in TerrainLook from, in TerrainLook to, float start, float now)
        {
            var left = LookLeft(now - start);
            return new TerrainLook
            {
                Look = math.lerp(to.Look, from.Look, left),
                WeightsA = math.lerp(to.WeightsA, from.WeightsA, left),
                WeightsB = math.lerp(to.WeightsB, from.WeightsB, left),
            };
        }

        /// <summary>A unit normal as two numbers in 0..1 (octahedral, +Y the pole) — and back (the shader's UnpackEaseNormal).</summary>
        public static float2 PackNormal(float3 n)
        {
            n /= math.max(1e-6f, math.abs(n.x) + math.abs(n.y) + math.abs(n.z));
            var o = n.y >= 0f ? n.xz : (1f - math.abs(n.zx)) * math.select(new float2(-1f), new float2(1f), n.xz >= 0f);
            return o * 0.5f + 0.5f;
        }

        public static float3 UnpackNormal(float2 packed)
        {
            var f = packed * 2f - 1f;
            var n = new float3(f.x, 1f - math.abs(f.x) - math.abs(f.y), f.y);
            var t = math.saturate(-n.y);
            n.x += n.x >= 0f ? -t : t;
            n.z += n.z >= 0f ? -t : t;
            return math.normalize(n);
        }

        /// <summary>
        /// A look as <see cref="TerrainRefineJob"/> keeps it: x how loose and y how bound the ground is, zw the lighting normal — and over the first two, in twos,
        /// the normal of the shape before its relief (<see cref="ShapeSteps"/> steps each way): what a photo's projection is picked by leaps no more than the light.
        /// </summary>
        public static float4 PackLook(float2 loose, float3 light, float3 shape) => new float4(math.saturate(loose) + 2f * math.round(PackNormal(shape) * ShapeSteps), PackNormal(light));

        /// <summary><see cref="PackLook"/>: how fine the shape's normal is kept.</summary>
        public const float ShapeSteps = 1023f;

        /// <summary><see cref="PackLook"/> read back (the terrain shader does the same).</summary>
        public static float2 LooseOf(float4 look) => look.xy - 2f * math.floor(look.xy * 0.5f);

        /// <inheritdoc cref="LooseOf"/>
        public static float3 ShapeOf(float4 look) => UnpackNormal(math.floor(look.xy * 0.5f) / ShapeSteps);
    }

    /// <summary>What a terrain vertex looks like, besides where it is.</summary>
    public struct TerrainLook
    {
        /// <summary>x = how much of its ground is loose (0..1), y = how much is bound by the support spray, zw = the lighting normal (<see cref="TerrainEase.PackNormal"/>).</summary>
        public float4 Look;
        /// <summary>The ground layers' weights (0–3 and 4–7), as in <see cref="TerrainVertex"/>.</summary>
        public float4 WeightsA, WeightsB;
    }

    /// <summary>Vertex stream 1 of a terrain chunk: where the vertex is drawn from and since when, and the look it is drawn from.</summary>
    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    public struct TerrainEaseVertex
    {
        /// <summary>xyz = drawn from here (chunk space), w = since (the ease clock).</summary>
        public float4 From;
        public TerrainLook Look;
    }

    /// <summary>
    /// What <see cref="SurfaceNetsJob"/> remembers between rebuilds: for the cells of the world, where each one's vertex
    /// is drawn from and to (in the grid's own space, metres — not a chunk's), and with what look.
    ///
    /// Every cell has one entry, kept by the chunk it lies in. A chunk also builds vertices for the layer of cells just
    /// outside it (they belong to its neighbours): it reads their entries, as the neighbours themselves do. So every
    /// chunk that draws a copy of a vertex works its ease out from the same numbers — the copies cannot part, and the
    /// seam between two chunks stays shut while they ease (it opened into holes when each chunk remembered its own
    /// copy and looked for a new vertex's origin among its own cells only).
    ///
    /// Only chunks rebuilt lately have a slot. Each slot has two buffers: the one that says what is drawn now is read
    /// by everybody during a batch of rebuilds, the other is written by the slot's own chunk, and then they change
    /// places (<see cref="Wrote"/>). A slot is given up only once its chunk has long come to rest.
    /// </summary>
    public sealed class TerrainEaseHistory : IDisposable
    {
        /// <summary>A chunk not rebuilt for this long (s) has come to rest: its slot may go to another.</summary>
        public const float SettleSeconds = 2f;
        /// <summary>Entries of the chunks around a chunk, itself included (3 × 3 × 3).</summary>
        public const int Around = 27;
        /// <summary>The chunk itself among <see cref="Around"/>.</summary>
        public const int Self = 13;

        private readonly int _cells, _capacity;
        private readonly Dictionary<int, int> _slotOf = new Dictionary<int, int>();
        private readonly int[] _owner;
        private readonly long[] _used;
        private readonly float[] _usedAt;
        private readonly bool[] _fresh;
        private long _batch;

        /// <summary>Per slot × buffer × cell: drawn from (xyz, grid space) since (w). Length 1 when there are no slots.</summary>
        public NativeArray<float4> From;
        /// <summary>Per slot × buffer × cell: going to (x = NaN: no vertex).</summary>
        public NativeArray<float3> To;
        /// <summary>Per slot × buffer × cell: the look it is drawn from, and the one it is going to.</summary>
        public NativeArray<TerrainLook> FromLook, ToLook;
        /// <summary>Per slot: which of its two buffers says what is drawn now.</summary>
        public NativeArray<byte> Which;

        /// <param name="chunkSize">Cells along a chunk's side.</param>
        /// <param name="slots">Chunks remembered at a time; 0 = none (nothing is eased: tests of the mesher alone).</param>
        public TerrainEaseHistory(int chunkSize, int slots)
        {
            _cells = TerrainEase.Cells(chunkSize);
            _capacity = Mathf.Max(0, slots);
            _owner = new int[_capacity];
            _used = new long[_capacity];
            _usedAt = new float[_capacity];
            _fresh = new bool[_capacity];
            for (var i = 0; i < _capacity; i++) _owner[i] = int.MinValue;
            var length = Mathf.Max(1, _capacity * 2 * _cells);
            From = new NativeArray<float4>(length, Allocator.Persistent);
            To = new NativeArray<float3>(length, Allocator.Persistent);
            FromLook = new NativeArray<TerrainLook>(length, Allocator.Persistent);
            ToLook = new NativeArray<TerrainLook>(length, Allocator.Persistent);
            Which = new NativeArray<byte>(Mathf.Max(1, _capacity), Allocator.Persistent);
        }

        /// <summary>The index of the chunk at an offset (each -1, 0 or 1) among the <see cref="Around"/> of a chunk.</summary>
        public static int AroundIndex(int dx, int dy, int dz) => dx + 1 + (dy + 1) * 3 + (dz + 1) * 9;

        /// <summary>A new batch of rebuilds: slots handed out in it are not taken over within it.</summary>
        public void Begin() => _batch++;

        /// <summary>
        /// The slot to read what is drawn of this chunk from, or -1: it has none, or has just been given one and has
        /// written nothing into it yet. Does not count as a use of it.
        /// </summary>
        public int Peek(int chunkKey) => _slotOf.TryGetValue(chunkKey, out var slot) && !_fresh[slot] ? slot : -1;

        /// <summary>
        /// The slot of a chunk being rebuilt at <paramref name="now"/> (the ease clock). A chunk without one takes over
        /// the least recently used slot whose chunk has come to rest — if <paramref name="mayTake"/>; -1 = none.
        /// </summary>
        public int Slot(int chunkKey, float now, bool mayTake = true)
        {
            if (_slotOf.TryGetValue(chunkKey, out var slot))
            {
                _used[slot] = _batch;
                _usedAt[slot] = now;
                return slot;
            }

            if (!mayTake) return -1;
            var best = -1;
            for (var i = 0; i < _capacity; i++)
            {
                if (_used[i] >= _batch) continue; // in use by this batch
                if (_owner[i] == int.MinValue)
                {
                    best = i; // nobody's
                    break;
                }

                // Its chunk may still be on its way: what the neighbours read of it must stay.
                if (now - _usedAt[i] < SettleSeconds) continue;
                if (best < 0 || _usedAt[i] < _usedAt[best]) best = i;
            }

            if (best < 0) return -1;
            if (_owner[best] != int.MinValue) _slotOf.Remove(_owner[best]);
            _owner[best] = chunkKey;
            _slotOf[chunkKey] = best;
            _used[best] = _batch;
            _usedAt[best] = now;
            Which[best] = 0;
            _fresh[best] = true;
            var nothing = new float3(float.NaN, 0f, 0f);
            for (int c = best * 2 * _cells, end = c + 2 * _cells; c < end; c++) To[c] = nothing; // it remembers nothing of this chunk yet
            return best;
        }

        /// <summary>The slot's chunk has been rebuilt: what it wrote is what is drawn now.</summary>
        public void Wrote(int slot)
        {
            if (slot < 0 || slot >= _capacity) return;
            Which[slot] = (byte)(1 - Which[slot]);
            _fresh[slot] = false;
        }

        /// <summary>Forgets a chunk (it was rebuilt without easing: what is remembered of it is no longer what is drawn).</summary>
        public void Forget(int chunkKey)
        {
            if (!_slotOf.TryGetValue(chunkKey, out var slot)) return;
            _slotOf.Remove(chunkKey);
            _owner[slot] = int.MinValue;
            _used[slot] = 0;
        }

        /// <summary>For a batch of <paramref name="count"/> chunks none of which, nor any around them, is remembered (all -1).</summary>
        public static NativeArray<int> NoneAround(int count, Allocator allocator)
        {
            var slots = new NativeArray<int>(count * Around, allocator, NativeArrayOptions.UninitializedMemory);
            for (var i = 0; i < slots.Length; i++) slots[i] = -1;
            return slots;
        }

        public void Dispose()
        {
            if (From.IsCreated) From.Dispose();
            if (To.IsCreated) To.Dispose();
            if (FromLook.IsCreated) FromLook.Dispose();
            if (ToLook.IsCreated) ToLook.Dispose();
            if (Which.IsCreated) Which.Dispose();
        }
    }
}
