using Unity.Mathematics;

namespace Loam
{
    /// <summary>
    /// Something lying in the field that is not ground — a conveyor belt, a crate — as a turned box
    /// (<see cref="VoxelGrid.SetSolids"/>). The grains collide with it as with the ground: they land on it, lie on it, slide
    /// and roll off it, never fall through it. And the ground never rises into it. Its top may move (<see cref="Surface"/>):
    /// what lies on it is carried.
    /// </summary>
    public struct SolidBox
    {
        /// <summary>Its middle (m; in the grid's space — from its origin — for <see cref="VoxelGrid.SetSolids"/>).</summary>
        public float3 Center;
        /// <summary>How it is turned.</summary>
        public quaternion Rotation;
        /// <summary>Half its size along its own axes (m).</summary>
        public float3 Half;
        /// <summary>
        /// How fast its top moves (m/s, world; zero for most boxes): a running belt's. A grain on its top is dragged along
        /// by friction, as on the ground it is held — it rides it, and goes off its end. (A belt standing still to the
        /// grains stopped the clods it poured off its head on its own last centimetres: 17.12.)
        /// </summary>
        public float3 Surface;

        /// <summary>
        /// How deep a ball (centre <paramref name="p"/>, radius <paramref name="r"/>) is in the box, and the way out of it
        /// (<paramref name="n"/>, world): to the nearest point of its surface — or, its centre inside the box, through the
        /// nearest of its sides; through its top only from its upper half (it came down onto it from above); never through
        /// its underside (a box lies on something: out of it is into the ground). 0 if the ball does not touch it.
        /// (Through the nearest face that did not look down, a clod a belt was let down onto came out on the belt's top —
        /// a belt is thinner than it is wide — and rode off on it.)
        /// </summary>
        public float Penetration(float3 p, float r, out float3 n)
        {
            n = default;
            var local = math.mul(math.conjugate(Rotation), p - Center);
            var d = local - math.clamp(local, -Half, Half);
            var d2 = math.lengthsq(d);
            if (d2 > 1e-10f)
            {
                if (d2 >= r * r) return 0f;
                var len = math.sqrt(d2);
                n = math.mul(Rotation, d / len);
                return r - len;
            }

            var best = float.MaxValue;
            for (var axis = 0; axis < 3; axis++)
            for (var side = -1; side <= 1; side += 2)
            {
                var face = float3.zero;
                face[axis] = side;
                var world = math.mul(Rotation, face);
                if (world.y < -0.5f) continue;
                var gap = Half[axis] - side * local[axis];
                if (world.y > 0.5f && gap > Half[axis]) continue; // its top, from its lower half
                if (gap >= best) continue;
                best = gap;
                n = world;
            }

            return best + r;
        }

        /// <summary>
        /// The lowest point of the box straight over or under (<paramref name="x"/>, <paramref name="z"/>): where a vertical
        /// line there goes into it from below. False if the line misses it.
        /// </summary>
        public bool Bottom(float x, float z, out float y)
        {
            y = 0f;
            var inv = math.conjugate(Rotation);
            var o = math.mul(inv, new float3(x, 0f, z) - Center);
            var dir = math.mul(inv, new float3(0f, 1f, 0f));
            float near = float.NegativeInfinity, far = float.PositiveInfinity;
            for (var a = 0; a < 3; a++)
            {
                if (math.abs(dir[a]) < 1e-6f)
                {
                    if (math.abs(o[a]) > Half[a]) return false;
                    continue;
                }

                var t1 = (-Half[a] - o[a]) / dir[a];
                var t2 = (Half[a] - o[a]) / dir[a];
                near = math.max(near, math.min(t1, t2));
                far = math.min(far, math.max(t1, t2));
                if (near > far) return false;
            }

            y = near; // (the line is (x, t, z): t is the height)
            return true;
        }

        /// <summary>Whether the box lies under <paramref name="p"/>, within <paramref name="reach"/> m straight down.</summary>
        public bool Under(float3 p, float reach)
        {
            var inv = math.conjugate(Rotation);
            var o = math.mul(inv, p - Center);
            var dir = math.mul(inv, new float3(0f, -1f, 0f));
            float near = 0f, far = reach;
            for (var a = 0; a < 3; a++)
            {
                if (math.abs(dir[a]) < 1e-6f)
                {
                    if (math.abs(o[a]) > Half[a]) return false;
                    continue;
                }

                var t1 = (-Half[a] - o[a]) / dir[a];
                var t2 = (Half[a] - o[a]) / dir[a];
                near = math.max(near, math.min(t1, t2));
                far = math.min(far, math.max(t1, t2));
                if (near > far) return false;
            }

            return true;
        }
    }
}
