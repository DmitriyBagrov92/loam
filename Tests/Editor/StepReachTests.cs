using NUnit.Framework;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>How long a step is that is begun before its frame's length is known (<see cref="StepReach"/>).</summary>
    public class StepReachTests
    {
        private const float Picture = 1f / 120f; // (of the screen)

        /// <summary>
        /// Runs a clock of the grains over frames of these lengths (in pictures of the screen), as a game does. How many frames they were behind at, how
        /// many they were drawn at from before their last step's beginning, and the most they were ahead (s).
        /// </summary>
        private static (int behind, int lost, float most) Run(float[] pictures, int frames, bool shy = false)
        {
            var reach = new StepReach();
            double now = 0, from = 0, clock = 0; // (their last step went from … to …)
            float most = 0f, last = pictures[0] * Picture;
            int behind = 0, lost = 0;
            for (var f = 0; f < frames; f++)
            {
                var frame = pictures[f % pictures.Length] * Picture;
                now += frame;
                if (f >= StepReach.Frames)
                {
                    if (now > clock + 1e-4) behind++;
                    if (now < from - 1e-4) lost++;
                    most = Mathf.Max(most, (float)(clock - now));
                }

                var ahead = (float)(clock - now);
                var step = reach.Next(frame, ahead);
                if (shy) step = Mathf.Max(0f, Mathf.Min(frame, last) - ahead);
                last = frame;
                if (step <= 0f) continue;
                from = clock;
                clock += step;
            }

            return (behind, lost, most);
        }

        private static readonly float[][] Paces =
        {
            new[] { 1f }, new[] { 2f }, new[] { 3f }, // even
            new[] { 1f, 2f }, new[] { 1f, 1f, 2f, 1f, 1f, 1f, 2f, 2f }, new[] { 2f, 2f, 3f, 2f }, new[] { 1f, 2f, 2f, 1f, 1f, 1f, 1f, 2f, 2f, 2f }, // held up by the screen now and then
            new[] { 1f, 2f, 3f, 1.3333f }, new[] { 1.2f, 1.7f, 1.4f, 1.1f, 1.9f, 1.5f }, // not held by it at all
        };

        [Test]
        public void TheStepReachesTheFramesTime([Values(0, 1, 2, 3, 4, 5, 6, 7, 8)] int pace)
        {
            var (behind, lost, most) = Run(Paces[pace], 400);
            Assert.AreEqual(0, behind, "frames whose time the grains had not got to: where they are has to be guessed");
            Assert.AreEqual(0, lost, "frames before the step's own beginning: there is no way to draw them on");
            Assert.Less(most, 2.1f * Picture, "and it runs no farther ahead than it has to");
            if (Paces[pace].Length > 1) Assert.Greater(Run(Paces[pace], 400, shy: true).behind, 40, "(as long as the shorter of the last two frames, it did not)");
        }

        [TestCase(1)]
        [TestCase(2)]
        [TestCase(4)]
        public void AtAnEvenPace_ItIsTheFrameItself(int pictures)
        {
            var reach = new StepReach();
            for (var f = 0; f < 30; f++) Assert.AreEqual(pictures * Picture, reach.Next(pictures * Picture, 0f), 1e-6f, $"frame {f}");
        }

        /// <summary>One long frame (something was loaded) does not have the grains run far ahead of the picture for the next ones.</summary>
        [TestCase(6)]
        [TestCase(12)]
        [TestCase(30)]
        public void AfterAHitch_ItReachesAFrameTooFarAtMost(int hitch)
        {
            var reach = new StepReach();
            for (var f = 0; f < 20; f++) reach.Next(Picture, 0f);
            Assert.AreEqual(hitch * Picture, reach.Next(hitch * Picture, 0f), 1e-6f, "the next may be as long");
            for (var f = 0; f < StepReach.Frames - 1; f++) Assert.LessOrEqual(reach.Next(Picture, 0f), 2f * Picture + 1e-6f, $"{f} frames after it");
            Assert.AreEqual(Picture, reach.Next(Picture, 0f), 1e-6f, "and it is forgotten soon");
        }

        /// <summary>A single frame of a millisecond or two (one that comes right after a hitch) says nothing of the next ones.</summary>
        [TestCase(0.1f)]
        [TestCase(0.25f)]
        [TestCase(0.5f)]
        public void OneOddShortFrame_ChangesNothing(float odd)
        {
            var (a, b) = (new StepReach(), new StepReach());
            for (var f = 0; f < 20; f++)
            {
                a.Next(f % 2 == 0 ? Picture : 2f * Picture, 0f);
                b.Next(f % 2 == 0 ? Picture : 2f * Picture, 0f);
            }

            b.Next(odd * Picture, 0f);
            for (var f = 0; f < 10; f++)
            {
                var frame = f % 2 == 0 ? Picture : 2f * Picture;
                Assert.AreEqual(a.Next(frame, 0.5f * Picture), b.Next(frame, 0.5f * Picture), 1e-6f, $"{f} frames after it");
            }
        }

        [Test]
        public void ItGoesOnForHours()
        {
            var reach = new StepReach();
            for (var f = 0; f < 100000; f++) reach.Next(f % 2 == 0 ? Picture : 2f * Picture, 0f);
            Assert.AreEqual(2f * Picture, reach.Next(Picture, 0f), 1e-6f);
            Assert.AreEqual(2f * Picture, reach.Next(2f * Picture, 0f), 1e-6f);
        }
    }
}
