using System;
using Unity.Burst;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;

namespace Loam
{
    /// <summary>
    /// A per-column amount (on/off, or anything between — turf under a sprinkle of soil) on 0.5 m voxel columns, turned into a smooth field at <see cref="Scale"/>× the resolution: each
    /// fine texel is a soft-kernel average of the flags around it, so its 0.5 contour is a rounded curve instead of the
    /// staircase/45° outline a bilinear lookup of the raw flags draws. Only the window around changed columns is redone.
    /// What is shown (<see cref="Pixels"/>) eases toward that over <see cref="FadeSeconds"/>, so a change (turf torn off by
    /// a scoop) fades in instead of popping.
    /// </summary>
    public sealed class SoftMask
    {
        /// <summary>Fine texels per column along each axis.</summary>
        public const int Scale = 4;

        /// <summary>Kernel radius in columns (≈ 0.7 m at 0.5 m voxels).</summary>
        public const float Radius = 1.4f;

        /// <summary>Seconds a texel takes to go all the way from on to off.</summary>
        public const float FadeSeconds = 0.6f;

        private readonly int _sx, _sz;
        private readonly byte[] _flags;
        private readonly byte[] _target;
        private int _x0 = int.MaxValue, _z0 = int.MaxValue, _x1 = -1, _z1 = -1;
        private int _ex0 = int.MaxValue, _ez0 = int.MaxValue, _ex1 = -1, _ez1 = -1; // fine texels still easing
        private float _easeCarry;

        public SoftMask(int sizeX, int sizeZ, byte initial)
        {
            _sx = sizeX;
            _sz = sizeZ;
            _flags = new byte[sizeX * sizeZ];
            for (var i = 0; i < _flags.Length; i++) _flags[i] = (byte)(initial != 0 ? 255 : 0);
            Pixels = new byte[sizeX * Scale * sizeZ * Scale];
            for (var i = 0; i < Pixels.Length; i++) Pixels[i] = (byte)(initial != 0 ? 255 : 0);
            _target = (byte[])Pixels.Clone();
        }

        public int Width => _sx * Scale;
        public int Height => _sz * Scale;

        /// <summary>The smooth field as shown now (R8, row-major, <see cref="Width"/> × <see cref="Height"/>).</summary>
        public byte[] Pixels { get; }

        public bool Dirty => _x1 >= 0;

        /// <summary>On, as a yes or no: more than half there.</summary>
        public bool Get(int x, int z) => _flags[z * _sx + x] >= 128;

        /// <summary>How much is there (0..255).</summary>
        public byte Amount(int x, int z) => _flags[z * _sx + x];

        public void Set(int x, int z, bool on) => Set(x, z, (byte)(on ? 255 : 0));

        public void Set(int x, int z, byte v)
        {
            var i = z * _sx + x;
            if (_flags[i] == v) return;
            _flags[i] = v;
            _x0 = Math.Min(_x0, x);
            _z0 = Math.Min(_z0, z);
            _x1 = Math.Max(_x1, x);
            _z1 = Math.Max(_z1, z);
        }

        /// <summary>Recomputes the fine texels the changed columns reach (what <see cref="Ease"/> heads for). False when nothing changed.</summary>
        public bool Flush()
        {
            if (!Dirty) return false;
            var r = (int)Math.Ceiling(Radius);
            int fx0 = Math.Max(0, (_x0 - r) * Scale), fz0 = Math.Max(0, (_z0 - r) * Scale);
            int fx1 = Math.Min(Width - 1, (_x1 + r + 1) * Scale), fz1 = Math.Min(Height - 1, (_z1 + r + 1) * Scale);
            _x0 = _z0 = int.MaxValue;
            _x1 = _z1 = -1;
            _ex0 = Math.Min(_ex0, fx0);
            _ez0 = Math.Min(_ez0, fz0);
            _ex1 = Math.Max(_ex1, fx1);
            _ez1 = Math.Max(_ez1, fz1);
            unsafe
            {
                fixed (byte* flags = _flags, target = _target)
                    new FlushJob { Flags = flags, Target = target, Sx = _sx, Sz = _sz, Width = Width, X0 = fx0, Z0 = fz0, X1 = fx1, Z1 = fz1 }.Run();
            }

            return true;
        }

        /// <summary>Moves what is shown toward the target by <paramref name="dt"/> seconds of fading. True when anything moved.</summary>
        public bool Ease(float dt)
        {
            if (_ex1 < 0) return false;
            _easeCarry += 255f * dt / FadeSeconds;
            var step = (int)_easeCarry;
            if (step < 1) return false;
            _easeCarry -= step;
            var moved = 0;
            unsafe
            {
                fixed (byte* pixels = Pixels, target = _target)
                    new EaseJob { Pixels = pixels, Target = target, Width = Width, X0 = _ex0, Z0 = _ez0, X1 = _ex1, Z1 = _ez1, Step = step, Moved = &moved }.Run();
            }

            var moving = moved != 0;
            if (!moving)
            {
                _ex0 = _ez0 = int.MaxValue;
                _ex1 = _ez1 = -1;
                _easeCarry = 0f;
            }

            return moving;
        }

        /// <summary>
        /// <see cref="Flush"/>'s work: each fine texel of the window, a soft-kernel average of the columns around it. (In plain
        /// C# a blast's shower of ground — turf changing all over a crater — took a tenth of a frame each frame.)
        /// </summary>
        [BurstCompile]
        private unsafe struct FlushJob : IJob
        {
            [NativeDisableUnsafePtrRestriction] public byte* Flags;
            [NativeDisableUnsafePtrRestriction] public byte* Target;
            public int Sx, Sz, Width, X0, Z0, X1, Z1;

            public void Execute()
            {
                var r2 = Radius * Radius;
                for (var fz = Z0; fz <= Z1; fz++)
                for (var fx = X0; fx <= X1; fx++)
                {
                    // Fine texel centre in column units (column centres sit on integers, like the coarse texture's texels).
                    var cx = (fx + 0.5f) / Scale - 0.5f;
                    var cz = (fz + 0.5f) / Scale - 0.5f;
                    int ax = (int)math.ceil(cx - Radius), bx = (int)math.floor(cx + Radius);
                    int az = (int)math.ceil(cz - Radius), bz = (int)math.floor(cz + Radius);
                    float sum = 0f, wsum = 0f;
                    for (var z = az; z <= bz; z++)
                    for (var x = ax; x <= bx; x++)
                    {
                        float dx = x - cx, dz = z - cz;
                        var d2 = dx * dx + dz * dz;
                        if (d2 >= r2) continue;
                        var t = 1f - d2 / r2;
                        var w = t * t;
                        // Outside the field counts as the nearest edge column (no dark rim at the border).
                        var on = Flags[math.clamp(z, 0, Sz - 1) * Sx + math.clamp(x, 0, Sx - 1)];
                        sum += w * (on / 255f);
                        wsum += w;
                    }

                    Target[fz * Width + fx] = (byte)(int)math.round(wsum > 0f ? sum / wsum * 255f : 0f);
                }
            }
        }

        /// <summary><see cref="Ease"/>'s work: every texel of the easing window a step nearer its target.</summary>
        [BurstCompile]
        private unsafe struct EaseJob : IJob
        {
            [NativeDisableUnsafePtrRestriction] public byte* Pixels;
            [NativeDisableUnsafePtrRestriction] public byte* Target;
            [NativeDisableUnsafePtrRestriction] public int* Moved;
            public int Width, X0, Z0, X1, Z1, Step;

            public void Execute()
            {
                var moving = 0;
                for (var fz = Z0; fz <= Z1; fz++)
                for (var fx = X0; fx <= X1; fx++)
                {
                    var i = fz * Width + fx;
                    int shown = Pixels[i], target = Target[i];
                    if (shown == target) continue;
                    Pixels[i] = (byte)(shown < target ? math.min(target, shown + Step) : math.max(target, shown - Step));
                    moving = 1;
                }

                *Moved = moving;
            }
        }
    }
}
