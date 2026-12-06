using UnityEngine;

namespace Loam
{
    /// <summary>
    /// Ring buffer of recent ground edits (centre + radius + time) — the terrain shader darkens and wets freshly cut
    /// ground inside them and lets it dry out. Repeated bites in the same spot refresh one entry instead of filling the
    /// buffer. Pure data (no Unity objects), so it is unit-testable; a host uploads it as shader globals.
    /// </summary>
    public sealed class FreshCuts
    {
        public const int Capacity = 32;

        public readonly Vector4[] Spheres = new Vector4[Capacity]; // xyz = centre, w = radius
        public readonly Vector4[] Times = new Vector4[Capacity];   // x = time of the cut

        private readonly float _lifetime;

        public FreshCuts(float lifetime) => _lifetime = lifetime;

        public int Count { get; private set; }

        /// <summary>True when the arrays changed since the last <see cref="ClearDirty"/>.</summary>
        public bool Dirty { get; private set; }

        public void ClearDirty() => Dirty = false;

        public void Add(Vector3 centre, float radius, float time)
        {
            // Continuing to dig in the same place: grow and refresh the existing entry.
            for (var i = 0; i < Count; i++)
            {
                var s = Spheres[i];
                var d = Vector3.Distance(centre, s);
                if (d < Mathf.Max(radius, s.w) * 0.6f)
                {
                    var r = Mathf.Min(Mathf.Max(s.w, d + radius), radius * 3f);
                    var c = Vector3.Lerp(s, centre, 0.35f);
                    Spheres[i] = new Vector4(c.x, c.y, c.z, r);
                    Times[i] = new Vector4(time, 0f, 0f, 0f);
                    Dirty = true;
                    return;
                }
            }

            var slot = Count < Capacity ? Count++ : Oldest();
            Spheres[slot] = new Vector4(centre.x, centre.y, centre.z, radius);
            Times[slot] = new Vector4(time, 0f, 0f, 0f);
            Dirty = true;
        }

        /// <summary>Drops entries older than the lifetime (fully dry).</summary>
        public void Expire(float now)
        {
            for (var i = Count - 1; i >= 0; i--)
            {
                if (now - Times[i].x <= _lifetime) continue;
                Count--;
                Spheres[i] = Spheres[Count];
                Times[i] = Times[Count];
                Dirty = true;
            }
        }

        public void Clear()
        {
            Dirty |= Count > 0;
            Count = 0;
        }

        private int Oldest()
        {
            var best = 0;
            for (var i = 1; i < Count; i++)
                if (Times[i].x < Times[best].x) best = i;
            return best;
        }
    }
}
