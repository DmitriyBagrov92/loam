using NUnit.Framework;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;

namespace Loam.Tests
{
    /// <summary>
    /// The surface's smoothing and its relief are worked out by every short cut there is — rows of samples as bits, only the cells the surface goes through, four numbers at a time — and come to
    /// the last bit to what they are worked out plainly (<see cref="PlainSurface"/>). In ground of every kind, in pieces of every size: a row of a large one is longer than the bits of one number.
    /// </summary>
    public class PlainSurfaceTests
    {
        [BurstCompile(CompileSynchronously = true)]
        private struct Smoothed : IJob
        {
            [ReadOnly] public NativeArray<byte> Density;
            public int3 Size, First;
            public int Side;
            public NativeArray<float4> Out;
            public void Execute() => SurfaceRelax.Vertices(Density, Size.x, Size.y, Size.z, First, Side, Out);
        }

        [Test]
        public void TheSurface_IsWhatItComesToPlainly([ValueSource(typeof(PlainSurface), nameof(PlainSurface.Grounds))] string what)
        {
            var there = 0;
            foreach (var size in new[] { new int3(48, 40, 44), new int3(9, 9, 9), new int3(70, 20, 21), new int3(3, 30, 30) })
            {
                using var d = PlainSurface.Ground(what, size);
                foreach (var side in size.x > 48 ? new[] { 50, 51, 52, 64 } : new[] { 1, 8, 16, 24 }) // (and six cells round it each way, and one before)
                {
                    var span = side + 1;
                    using NativeArray<float4> plain = new NativeArray<float4>(span * span * span, Allocator.TempJob), quick = new NativeArray<float4>(span * span * span, Allocator.TempJob);
                    foreach (var first in new[] { int3.zero, new int3(16, 16, 16), size - side, new int3(-9, 4, -5) })
                    {
                        new PlainSurface.Job { Density = d, Size = size, First = first, Side = side, Out = plain }.Run();
                        new Smoothed { Density = d, Size = size, First = first, Side = side, Out = quick }.Run();
                        for (var i = 0; i < plain.Length; i++)
                        {
                            if (plain[i].w > 0f) there++;
                            if (math.any(plain[i] != quick[i])) Assert.Fail($"{size}, {side} cells from {first}: cell ({i % span}, {i / (span * span)}, {i / span % span}) is {quick[i]}, plainly {plain[i]}");
                        }
                    }
                }
            }

            Assert.Greater(there, 2000, "there was a surface to work out");
        }

        [BurstCompile(CompileSynchronously = true)]
        private struct Roughened : IJob
        {
            public float Amplitude, Reach;
            public NativeArray<float3> Plain, Quick; // (place and normal by turns)

            public void Execute()
            {
                var rng = new Unity.Mathematics.Random(77);
                for (var i = 0; i < Plain.Length; i += 2)
                {
                    float3 at = rng.NextFloat3(-Reach, Reach), normal = rng.NextFloat3Direction(), other = at, turned = normal;
                    PlainSurface.Relief(ref at, ref normal, Amplitude);
                    TerrainDetail.Apply(ref other, ref turned, Amplitude);
                    (Plain[i], Plain[i + 1], Quick[i], Quick[i + 1]) = (at, normal, other, turned);
                }
            }
        }

        [TestCase(TerrainDetail.Natural, 20f)]
        [TestCase(TerrainDetail.Loose, 20f)]
        [TestCase(TerrainDetail.Loose, 900f)]
        [TestCase(0f, 20f)]
        public void TheRelief_IsWhatItComesToPlainly(float amplitude, float reach)
        {
            using NativeArray<float3> plain = new NativeArray<float3>(40000, Allocator.TempJob), quick = new NativeArray<float3>(40000, Allocator.TempJob);
            new Roughened { Amplitude = amplitude, Reach = reach, Plain = plain, Quick = quick }.Run();
            for (var i = 0; i < plain.Length; i++)
                if (math.any(plain[i] != quick[i])) Assert.Fail($"{(i % 2 == 0 ? "place" : "normal")} {i / 2} is {quick[i]}, plainly {plain[i]}");
        }
    }
}
