using System;
using System.Collections.Generic;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;

namespace Loam
{
    /// <summary>
    /// The relief of each kind of ground (<see cref="GroundRelief"/>) worked out once, as a block that repeats every
    /// <see cref="Tile"/> metres: how high it stands and which way it leans at each of its points. Worked out anew for every
    /// drawn point, rock alone (each facet the nearest of 27 sites, twice over, four times for its slope) took longer than
    /// all the rest of the drawing. Disposable; make one and keep it.
    /// </summary>
    public sealed class ReliefTable : IDisposable
    {
        /// <summary>Points along a side of the block, and its side (m): 6 cm apart, finer than the finest drawn ground.</summary>
        public const int Side = 96;
        public const float Tile = 6f;
        internal const int Block = Side * Side * Side;
        internal const float MostSlope = 2f;

        /// <summary>The blocks one after another: x, y, z the slope, w the height, each −127..127.</summary>
        internal NativeArray<uint> Points;
        /// <summary>Per relief given: which block is its own (−1: smooth).</summary>
        internal NativeArray<int> BlockOf;
        /// <summary>A number that tells this table from one of other reliefs (<see cref="TerrainRefineJob"/>: ground drawn with another is drawn anew).</summary>
        internal readonly uint Key;

        /// <summary>The kinds of ground that are asked for: 8 materials, then loose ground.</summary>
        private const int Kinds = 9;

        /// <summary>One table for these reliefs, in their order (<see cref="TerrainRefineJob"/>: 8 materials, then loose ground). Kinds past the last one given are smooth.</summary>
        public ReliefTable(IReadOnlyList<GroundRelief> reliefs)
        {
            var own = new List<GroundRelief>();
            BlockOf = new NativeArray<int>(math.max(reliefs.Count, Kinds), Allocator.Persistent);
            for (var i = reliefs.Count; i < Kinds; i++) BlockOf[i] = -1;
            for (var i = 0; i < reliefs.Count; i++)
            {
                var r = reliefs[i];
                Key = math.hash(new uint4(Key, math.asuint(new float3(r.Lumps, r.LumpsPerMeter, r.Facets)))) ^ math.hash(new float3(r.FacetsPerMeter, r.Broken, r.Bedded));
                if (r.Lumps <= 0f && r.Facets <= 0f)
                {
                    BlockOf[i] = -1;
                    continue;
                }

                var at = own.IndexOf(r);
                if (at < 0)
                {
                    at = own.Count;
                    own.Add(r);
                }

                BlockOf[i] = at;
            }

            Points = new NativeArray<uint>(math.max(1, own.Count * Block), Allocator.Persistent);
            if (own.Count == 0) return;
            var kinds = new NativeArray<GroundRelief>(own.ToArray(), Allocator.TempJob);
            var heights = new NativeArray<float>(own.Count * Block, Allocator.TempJob);
            var rise = new HeightJob { Reliefs = kinds, Heights = heights }.Schedule(heights.Length, 512);
            new SlopeJob { Heights = heights, Points = Points }.Schedule(heights.Length, 2048, rise).Complete();
            kinds.Dispose();
            heights.Dispose();
        }

        public void Dispose()
        {
            if (Points.IsCreated) Points.Dispose();
            if (BlockOf.IsCreated) BlockOf.Dispose();
        }

        private static int3 PointAt(int i) => new int3(i % Side, i / (Side * Side), i / Side % Side);
        private static int Index(int3 p) => (p.y * Side + p.z) * Side + p.x;

        /// <summary>A point of the grid's space (m) as the blocks see it: worked out once, asked of each block the ground there is made of.</summary>
        internal readonly struct Place
        {
            private readonly float3 _part;
            /// <summary>The four rows of points round it (y and z: both low, z on, y on, both on), and along them the one before it and the one after.</summary>
            private readonly int4 _rows;
            private readonly int _before, _after;

            public Place(float3 p)
            {
                var q = p * (Side / Tile);
                var c = (int3)math.floor(q);
                _part = q - c;
                c -= (int3)math.floor((float3)c / Side) * Side;
                var a = math.clamp(c, 0, Side - 1);
                var b = math.select(a + 1, 0, a + 1 >= Side);
                _rows = new int4(a.y, a.y, b.y, b.y) * (Side * Side) + new int4(a.z, b.z, a.z, b.z) * Side;
                _before = a.x;
                _after = b.x;
            }

            /// <summary>The slope (xyz, m/m) and the height (w, m) of a block there.</summary>
            public unsafe float4 Sample(uint* points, int block)
            {
                points += block * Block;
                uint* r0 = points + _rows.x, r1 = points + _rows.y, r2 = points + _rows.z, r3 = points + _rows.w;
                var low = math.lerp(math.lerp(Open(r0[_before]), Open(r0[_after]), _part.x), math.lerp(Open(r1[_before]), Open(r1[_after]), _part.x), _part.z);
                var high = math.lerp(math.lerp(Open(r2[_before]), Open(r2[_after]), _part.x), math.lerp(Open(r3[_before]), Open(r3[_after]), _part.x), _part.z);
                return math.lerp(low, high, _part.y) * new float4(MostSlope, MostSlope, MostSlope, TerrainRefineJob.MostRelief) / 127f;
            }

            private static float4 Open(uint v) => (int4)(new uint4(v, v >> 8, v >> 16, v >> 24) & 255u) - 128;
        }

        [BurstCompile]
        private struct HeightJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<GroundRelief> Reliefs;
            [WriteOnly] public NativeArray<float> Heights;

            public void Execute(int index)
            {
                var r = Reliefs[index / Block];
                var p = (float3)PointAt(index % Block) / Side; // (0..1 of the block)
                var h = 0f;
                if (r.Lumps > 0f)
                {
                    float n = Whole(r.LumpsPerMeter), n2 = Whole(r.LumpsPerMeter * 2.1f);
                    h += r.Lumps * (noise.pnoise(p * n, n) + r.Broken * noise.pnoise(p * n2 + 5f, n2));
                }

                if (r.Facets > 0f)
                {
                    h += Facets(p, Sites(r, 1f), 0u, r.Facets);
                    if (r.Broken > 0f) h += Facets(p, Sites(r, 2.1f), 77u, r.Facets * r.Broken);
                }

                Heights[index] = math.clamp(h, -TerrainRefineJob.MostRelief, TerrainRefineJob.MostRelief);
            }

            private static float Whole(float perMeter) => math.max(1f, math.round(perMeter * Tile));

            private static int3 Sites(in GroundRelief r, float finer) =>
                new int3((int)Whole(r.FacetsPerMeter * finer), (int)Whole(r.FacetsPerMeter * finer * (1f + r.Bedded)), (int)Whole(r.FacetsPerMeter * finer));

            /// <summary>Flat facets meeting in sharp edges: each site's own tilted plane, the nearest site's shown.</summary>
            private static float Facets(float3 at, int3 sites, uint salt, float depth)
            {
                var p = at * sites;
                var c = (int3)math.floor(p);
                var best = float.MaxValue;
                var h = 0f;
                for (var y = -1; y <= 1; y++)
                for (var z = -1; z <= 1; z++)
                for (var x = -1; x <= 1; x++)
                {
                    var o = c + new int3(x, y, z);
                    var r = Unity.Mathematics.Random.CreateFromIndex(math.hash((o + sites) % sites) + salt);
                    var d = p - (o + r.NextFloat3());
                    var l = math.lengthsq(d);
                    if (l >= best) continue;
                    best = l;
                    h = math.dot(d, r.NextFloat3Direction()) * depth + r.NextFloat(-0.3f, 0.3f) * depth;
                }

                return h;
            }
        }

        [BurstCompile]
        private struct SlopeJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<float> Heights;
            [WriteOnly] public NativeArray<uint> Points;

            public void Execute(int index)
            {
                var o = index / Block * Block;
                var p = PointAt(index - o);
                var slope = float3.zero;
                for (var axis = 0; axis < 3; axis++)
                {
                    int3 a = p, b = p;
                    a[axis] = (p[axis] + 1) % Side;
                    b[axis] = (p[axis] + Side - 1) % Side;
                    slope[axis] = (Heights[o + Index(a)] - Heights[o + Index(b)]) * (Side / Tile * 0.5f);
                }

                var v = new float4(slope / MostSlope, Heights[index] / TerrainRefineJob.MostRelief);
                var u = (uint4)(int4)(math.round(math.clamp(v, -1f, 1f) * 127f) + 128f);
                Points[index] = u.x | (u.y << 8) | (u.z << 16) | (u.w << 24);
            }
        }
    }
}
