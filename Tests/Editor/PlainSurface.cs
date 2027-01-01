using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// The ground's smoothed surface and its small relief worked out just as they are told — each cell by itself, asking all there is to ask, in no hurry. <see cref="SurfaceRelax.Vertices"/>
    /// and <see cref="TerrainDetail.Apply"/> take every short cut there is, and are held to this to the last bit: where two chunks meet each works the same vertices out for itself.
    /// </summary>
    internal static class PlainSurface
    {
        [BurstCompile(CompileSynchronously = true)]
        public struct Job : IJob
        {
            [ReadOnly] public NativeArray<byte> Density;
            public int3 Size, First;
            public int Side;
            public NativeArray<float4> Out;
            public void Execute() => Vertices(Density, Size, First, Side, Out);
        }

        /// <summary>Kinds of ground to try the meshers on, the last ones such as no game has.</summary>
        public static readonly string[] Grounds = { "hills", "dug with a knife", "crusts", "specks in the air", "bubbles in the ground", "nothing but noise" };

        public static NativeArray<byte> Ground(string what, int3 size)
        {
            var d = new NativeArray<byte>(size.x * size.y * size.z, Allocator.TempJob);
            var rng = new System.Random(5);
            for (var y = 0; y < size.y; y++)
            for (var z = 0; z < size.z; z++)
            for (var x = 0; x < size.x; x++)
            {
                var h = size.y * 0.5f + Mathf.Sin(x * 0.31f) * 2.2f + Mathf.Cos(z * 0.23f) * 1.7f;
                d[(y * size.z + z) * size.x + x] = what switch
                {
                    "hills" => (byte)Mathf.Clamp(Mathf.RoundToInt((h - y) * 90f + 128f), 0, 255),
                    "dug with a knife" => (byte)(y < h && !((x / 5 + z / 7) % 2 == 0 && y > h - 6) ? 255 : 0),
                    "crusts" => (byte)((y + x / 3) % 4 == 0 ? 200 + rng.Next(55) : rng.Next(90)),
                    "specks in the air" => (byte)(rng.NextDouble() < 0.04 ? 128 + rng.Next(127) : rng.Next(127)),
                    "bubbles in the ground" => (byte)(rng.NextDouble() < 0.04 ? rng.Next(127) : 128 + rng.Next(127)),
                    _ => (byte)rng.Next(256),
                };
            }

            return d;
        }

        private const float Iso = VoxelGrid.Iso - 0.5f;

        private static int At(int3 c, int3 size) => (c.y * size.z + c.z) * size.x + c.x;

        private static float3 Corner(int k) => new float3(k & 1, (k >> 1) & 1, (k >> 2) & 1);

        private static int3 Step(int j)
        {
            var step = int3.zero;
            step[j >> 1] = (j & 1) == 0 ? -1 : 1;
            return step;
        }

        private static void Vertices(NativeArray<byte> density, int3 size, int3 first, int side, NativeArray<float4> output)
        {
            const int k = SurfaceRelax.Iterations;
            int span = side + 1, wide = span + 2 * k, all = wide * wide * wide;
            var cells = new int3(wide);
            NativeArray<int> corners = new NativeArray<int>(all, Allocator.Temp), code = new NativeArray<int>(all, Allocator.Temp), rim = new NativeArray<int>(all, Allocator.Temp);
            NativeArray<float3> at = new NativeArray<float3>(all, Allocator.Temp), next = new NativeArray<float3>(all, Allocator.Temp), normal = new NativeArray<float3>(all, Allocator.Temp);
            NativeArray<float3> low = new NativeArray<float3>(all, Allocator.Temp), high = new NativeArray<float3>(all, Allocator.Temp);
            var apart = new NativeArray<int>(all, Allocator.Temp); // (bits: not smoothed toward that neighbour)

            // Where the surface goes through a cell, and which way it looks there.
            for (var i = 0; i < all; i++)
            {
                var c = first - (1 + k) + Cell(i, cells);
                if (math.any(c < 0) || math.any(c > size - 2)) continue;
                var d = new float4x2();
                for (var q = 0; q < 8; q++)
                {
                    d[q >> 2][q & 3] = density[At(c + (int3)Corner(q), size)];
                    if (d[q >> 2][q & 3] >= VoxelGrid.Iso) corners[i] |= 1 << q;
                }

                if (!Crossed(corners[i])) continue;
                float3 slope = 0f, sum = 0f;
                for (var q = 0; q < 8; q++) slope += (Corner(q) * 2f - 1f) * d[q >> 2][q & 3];
                normal[i] = math.lengthsq(slope) > 1e-6f ? -math.normalize(slope) : new float3(0f, 1f, 0f);
                var crossings = 0;
                for (var axis = 0; axis < 3; axis++)
                for (var q = 0; q < 8; q++)
                {
                    int a = q, b = q | (1 << axis);
                    if (a == b || ((corners[i] >> a) & 1) == ((corners[i] >> b) & 1)) continue;
                    float da = d[a >> 2][a & 3], db = d[b >> 2][b & 3];
                    sum += math.lerp(Corner(a), Corner(b), (Iso - da) / (db - da));
                    crossings++;
                }

                at[i] = sum / crossings;
                rim[i] = (c.x == 0 ? 1 : 0) | (c.x == size.x - 2 ? 2 : 0) | (c.z == 0 ? 4 : 0) | (c.z == size.z - 2 ? 8 : 0);
                if (rim[i] != 0) at[i] = OnTheRim(density, size, c, rim[i], at[i]);
            }

            // On which sides it lies on thin ground.
            for (var i = 0; i < all; i++)
            {
                if (!Crossed(corners[i])) continue;
                low[i] = -SurfaceRelax.Slack;
                high[i] = 1f + SurfaceRelax.Slack;
                for (var j = 0; j < 6; j++)
                {
                    int3 one = Cell(i, cells) + Step(j), two = one + Step(j);
                    var held = 0;
                    if (Inside(one, wide) && Crossed(corners[At(one, cells)]))
                    {
                        var along = math.dot(normal[i], normal[At(one, cells)]);
                        if (along < 0f) held = 1;
                        if (along < -0.5f) apart[i] |= 1 << j;
                    }
                    else if (Inside(two, wide) && Crossed(corners[At(two, cells)]) && math.dot(normal[i], normal[At(two, cells)]) < -0.5f) held = 2;

                    if (held == 0) continue;
                    code[i] |= held << (2 * j);
                    var reach = held == 1 ? 0f : 0.5f;
                    float3 lo = low[i], hi = high[i];
                    if ((j & 1) == 0) lo[j >> 1] = -reach;
                    else hi[j >> 1] = 1f + reach;
                    (low[i], high[i]) = (lo, hi);
                }
            }

            // Each toward the middle of those beside it, a few times.
            for (var pass = 0; pass < k; pass++)
            {
                for (var i = 0; i < all; i++)
                {
                    next[i] = at[i];
                    if (!Crossed(corners[i]) || rim[i] != 0) continue;
                    var sum = float3.zero;
                    var count = 0;
                    for (var j = 0; j < 6; j++)
                    {
                        var o = Cell(i, cells) + Step(j);
                        if (!Inside(o, wide) || !Crossed(corners[At(o, cells)]) || ((apart[i] >> j) & 1) != 0) continue;
                        sum += Step(j) + at[At(o, cells)];
                        count++;
                    }

                    if (count == 0) continue;
                    var move = SurfaceRelax.Rate * (sum / count - at[i]);
                    var outward = math.dot(move, normal[i]);
                    if (outward > 0f) move -= normal[i] * (outward * (1f - SurfaceRelax.ConcaveShare));
                    next[i] = math.clamp(at[i] + move, low[i], high[i]);
                }

                (at, next) = (next, at);
            }

            var specks = Specks(corners, cells);
            for (var i = 0; i < span * span * span; i++)
            {
                var of = At(Cell(i, span) + k, cells);
                output[i] = !Crossed(corners[of]) || specks[of] ? float4.zero : new float4(at[of], 1f + code[of]);
            }
        }

        private static bool Crossed(int corners) => corners != 0 && corners != 255;

        private static bool Inside(int3 c, int wide) => math.all(c >= 0) && math.all(c < wide);

        private static int3 Cell(int i, int3 cells) => new int3(i % cells.x, i / (cells.x * cells.z), i / cells.x % cells.z);

        /// <summary>The pieces of the surface joined to nothing else that are too small to be drawn. (One that reaches the edge of what is looked at is none.)</summary>
        private static NativeArray<bool> Specks(NativeArray<int> corners, int3 cells)
        {
            var specks = new NativeArray<bool>(corners.Length, Allocator.Temp);
            var seen = new NativeArray<bool>(corners.Length, Allocator.Temp);
            var piece = new NativeList<int>(64, Allocator.Temp);
            for (var s = 0; s < corners.Length; s++)
            {
                if (seen[s] || !Crossed(corners[s])) continue;
                piece.Clear();
                piece.Add(s);
                seen[s] = true;
                var whole = true;
                for (var h = 0; h < piece.Length; h++)
                {
                    var c = Cell(piece[h], cells);
                    if (math.any(c == 0) || math.any(c == cells - 1)) whole = false;
                    for (var j = 0; j < 6; j++)
                    {
                        // (Two are joined where the face between their cells has ground on it, and air.)
                        int ground = 0, axis = j >> 1;
                        for (var q = 0; q < 8; q++)
                            if (((q >> axis) & 1) == (j & 1) && ((corners[piece[h]] >> q) & 1) != 0) ground++;
                        var o = c + Step(j);
                        if (ground == 0 || ground == 4 || !Inside(o, cells.x) || !Crossed(corners[At(o, cells)]) || seen[At(o, cells)]) continue;
                        seen[At(o, cells)] = true;
                        piece.Add(At(o, cells));
                    }
                }

                for (var h = 0; h < piece.Length && whole && piece.Length <= SurfaceRelax.Speck; h++) specks[piece[h]] = true;
            }

            return specks;
        }

        /// <summary>A vertex of the world's rim: on the boundary itself, as high as the columns there have their surface.</summary>
        private static float3 OnTheRim(NativeArray<byte> density, int3 size, int3 c, int sides, float3 inCell)
        {
            var p = inCell;
            p.x = (sides & 1) != 0 ? 0f : (sides & 2) != 0 ? 1f : 0.5f;
            p.z = (sides & 4) != 0 ? 0f : (sides & 8) != 0 ? 1f : 0.5f;
            var sum = 0f;
            var columns = 0;
            for (var k = 0; k < 4; k++)
            {
                if (((sides & 3) != 0 && (k & 1) != (int)p.x) || ((sides & 12) != 0 && k >> 1 != (int)p.z)) continue;
                for (var near = 0; near < 5; near++)
                {
                    var y = c.y + (near == 1 ? 1 : near == 2 ? -1 : near == 3 ? 2 : near == 4 ? -2 : 0);
                    if (y < 0 || y + 1 >= size.y) continue;
                    float a = density[At(new int3(c.x + (k & 1), y, c.z + (k >> 1)), size)], b = density[At(new int3(c.x + (k & 1), y + 1, c.z + (k >> 1)), size)];
                    if (a >= VoxelGrid.Iso == b >= VoxelGrid.Iso) continue;
                    sum += y + (Iso - a) / (b - a);
                    columns++;
                    break;
                }
            }

            if (columns > 0) p.y = sum / columns - c.y;
            return p;
        }

        // ---------------------------------------------------------------- the relief

        public static void Relief(ref float3 cell, ref float3 normal, float amplitude)
        {
            if (amplitude <= 0f) return;
            const float e = 0.08f;
            float h = Height(cell), x = Height(cell + new float3(e, 0f, 0f)), y = Height(cell + new float3(0f, e, 0f)), z = Height(cell + new float3(0f, 0f, e));
            var slope = (new float3(x, y, z) - h) / e;
            cell += normal * (h * amplitude);
            slope -= normal * math.dot(slope, normal);
            var n = normal - slope * amplitude * 1.4f;
            normal = math.lengthsq(n) > 1e-8f ? math.normalize(n) : normal;
        }

        private static float Height(float3 p) => Noise(p * 1.9f) * 0.65f + Noise(p * 5.3f + 17.3f) * 0.35f;

        private static float Noise(float3 p)
        {
            var i = (int3)math.floor(p);
            var f = p - math.floor(p);
            f = f * f * (3f - 2f * f);
            float Value(int x, int y, int z) => (math.hash(i + new int3(x, y, z)) & 0xFFFFu) / 32767.5f - 1f;
            return math.lerp(math.lerp(math.lerp(Value(0, 0, 0), Value(1, 0, 0), f.x), math.lerp(Value(0, 1, 0), Value(1, 1, 0), f.x), f.y),
                math.lerp(math.lerp(Value(0, 0, 1), Value(1, 0, 1), f.x), math.lerp(Value(0, 1, 1), Value(1, 1, 1), f.x), f.y), f.z);
        }
    }
}
