using UnityEngine;

namespace Loam
{
    /// <summary>
    /// How long a step has to be that is begun before the frame it is for has begun (<see cref="GranularSolver.BeginStep"/> last of all in a frame,
    /// <see cref="GranularSolver.EndStep"/> first of all in the next): it has to reach as far as that frame may be long. A game that draws 90 frames a second on
    /// a screen of 120 pictures a second has frames of one picture and of two by turns. A step that reaches too far costs nothing: what flies is drawn
    /// back on the way it went. One that falls short leaves it to be guessed where the grains are.
    /// </summary>
    public sealed class StepReach
    {
        /// <summary>So many frames are looked back on: a third of a second or so. (After eight, a longer frame would come as a surprise again and again.)</summary>
        public const int Frames = 32;

        private readonly float[] _lately = new float[Frames];
        private int _seen;

        /// <summary>
        /// How long the next step is (s), after a frame of <paramref name="frame"/> seconds at whose end the grains are <paramref name="ahead"/> seconds ahead of
        /// the game's time; 0: begin none now. It reaches as far as the longest of the last frames, but no farther than this one and a short one together, and
        /// it waits if they are farther ahead than a short frame is long: they can be drawn back to where their last step began and no farther.
        /// <para>Ask once a frame, also when there is nothing to step: it learns the pace.</para>
        /// </summary>
        public float Next(float frame, float ahead)
        {
            _lately[_seen++ % Frames] = frame;
            float longest = 0f, shortest = float.MaxValue, brief = float.MaxValue;
            for (var i = Mathf.Min(_seen, Frames) - 1; i >= 0; i--)
            {
                var f = _lately[i];
                longest = Mathf.Max(longest, f);
                if (f < shortest) (brief, shortest) = (shortest, f);
                else if (f < brief) brief = f;
            }

            if (_seen == 2 * Frames) _seen = Frames; // (never so many that the count runs over)
            if (brief == float.MaxValue) brief = shortest;
            // (The second shortest is the measure: one odd frame of a millisecond or two, as they come after a hitch, says nothing of the next.)
            return ahead > brief * 1.25f ? 0f : Mathf.Max(0f, Mathf.Min(longest, frame + brief) - ahead);
        }
    }
}
