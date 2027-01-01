using UnityEngine;

namespace Loam
{
    /// <summary>
    /// Ring buffer of recent ground edits (centre + radius + time) — the terrain shader darkens and wets freshly cut
    /// ground inside them and lets it dry out. Repeated bites in the same spot refresh one entry instead of filling the
    /// buffer. Nothing of it leaps: a new cut gets wet, one dug at again grows and is fresh again, over
    /// <see cref="Soaking"/> seconds. Pure data (no Unity objects), so it is unit-testable; a host calls
    /// <see cref="Expire"/> once a frame and uploads it as shader globals.
    /// </summary>
    public sealed class FreshCuts
    {
        public const int Capacity = 32;

        /// <summary>As many cuts are kept at a time; the other places are for those that make room for new ones: they fade, they are not struck out.</summary>
        public const int Kept = Capacity - 4;

        /// <summary>Seconds in which a cut gets as wet as it will be. (All at once, the walls of a pit went dark within one frame at every bite.)</summary>
        public const float Soaking = 0.3f;

        /// <summary>The cuts as they are to be drawn now, by <see cref="Expire"/>: xyz = centre, w = radius.</summary>
        public readonly Vector4[] Spheres = new Vector4[Capacity];
        /// <summary>x = time of the cut (dries from then on), y = how much of it is there (0..1: it comes, or it makes room).</summary>
        public readonly Vector4[] Times = new Vector4[Capacity];

        /// <summary>Where each is going to, where from, and since when.</summary>
        private struct Way
        {
            public Vector4 To, From;
            public Vector2 Till, Since; // time of the cut, how much of it
            public float Start;
        }

        private readonly Way[] _ways = new Way[Capacity];
        private readonly float _lifetime;

        public FreshCuts(float lifetime) => _lifetime = lifetime;

        public int Count { get; private set; }

        /// <summary>True when the arrays changed since the last <see cref="ClearDirty"/>.</summary>
        public bool Dirty { get; private set; }

        public void ClearDirty() => Dirty = false;

        public void Add(Vector3 centre, float radius, float time)
        {
            // Continuing to dig in the same place: grow and refresh the existing entry.
            var kept = 0;
            for (var i = 0; i < Count; i++)
            {
                if (_ways[i].Till.y <= 0f) continue; // (making room already)
                kept++;
                var s = _ways[i].To;
                var d = Vector3.Distance(centre, s);
                if (d < Mathf.Max(radius, s.w) * 0.6f)
                {
                    var r = Mathf.Min(Mathf.Max(s.w, d + radius), radius * 3f);
                    var c = Vector3.Lerp(s, centre, 0.35f);
                    Send(i, new Vector4(c.x, c.y, c.z, r), new Vector2(time, 1f), time);
                    return;
                }
            }

            if (kept >= Kept) MakeRoom(time);
            var slot = Count < Capacity ? Count++ : Faintest();
            var sphere = new Vector4(centre.x, centre.y, centre.z, radius);
            Spheres[slot] = sphere;
            Times[slot] = new Vector4(time, 0f, 0f, 0f);
            Send(slot, sphere, new Vector2(time, 1f), time);
        }

        /// <summary>Once a frame: every cut as it is now, without those that are dry or have made room.</summary>
        public void Expire(float now)
        {
            for (var i = Count - 1; i >= 0; i--)
            {
                var w = _ways[i];
                if (now - w.Till.x > _lifetime || w.Till.y <= 0f && now - w.Start >= Soaking)
                {
                    Count--;
                    Spheres[i] = Spheres[Count];
                    Times[i] = Times[Count];
                    _ways[i] = _ways[Count];
                    Dirty = true;
                    continue;
                }

                var t = Mathf.Clamp01((now - w.Start) / Soaking);
                if (t >= 1f && Times[i].y >= 1f && Times[i].x == w.Till.x) continue; // (it is there)
                t = t * t * (3f - 2f * t);
                Spheres[i] = t >= 1f ? w.To : Vector4.Lerp(w.From, w.To, t);
                Times[i] = t >= 1f ? w.Till : Vector2.Lerp(w.Since, w.Till, t);
                Dirty = true;
            }
        }

        public void Clear()
        {
            Dirty |= Count > 0;
            Count = 0;
        }

        private void Send(int i, Vector4 sphere, Vector2 till, float now)
        {
            _ways[i] = new Way { To = sphere, From = Spheres[i], Till = till, Since = Times[i], Start = now };
            Dirty = true;
        }

        /// <summary>The oldest of those that are kept begins to fade.</summary>
        private void MakeRoom(float now)
        {
            var oldest = -1;
            for (var i = 0; i < Count; i++)
                if (_ways[i].Till.y > 0f && (oldest < 0 || _ways[i].Till.x < _ways[oldest].Till.x)) oldest = i;
            Send(oldest, _ways[oldest].To, new Vector2(_ways[oldest].Till.x, 0f), now);
        }

        /// <summary>Of those that make room, the one that has done so the longest.</summary>
        private int Faintest()
        {
            var best = -1;
            for (var i = 0; i < Count; i++)
                if (_ways[i].Till.y <= 0f && (best < 0 || _ways[i].Start < _ways[best].Start)) best = i;
            return best;
        }
    }
}
