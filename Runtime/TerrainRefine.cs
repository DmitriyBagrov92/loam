using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace Loam
{
    /// <summary>
    /// The small relief a kind of ground shows where it was dug (metres): only drawn, by <see cref="TerrainRefineJob"/> —
    /// never in the voxels, the collider or what the grains lie on. All zero: smooth ground.
    /// </summary>
    [System.Serializable]
    public struct GroundRelief
    {
        /// <summary>Soft lumps (soil, spoil): how high, and how many to a metre.</summary>
        public float Lumps, LumpsPerMeter;
        /// <summary>Flat facets meeting in edges (clay, rock): how deep, and how many to a metre.</summary>
        public float Facets, FacetsPerMeter;
        /// <summary>How much smaller breakage lies over it (0..1).</summary>
        public float Broken;
        /// <summary>How flat its beds are: 0 the same every way, 1 facets half as high as they are wide.</summary>
        public float Bedded;

        public static GroundRelief Soil => new GroundRelief { Lumps = 0.034f, LumpsPerMeter = 1.7f, Broken = 0.41f };
        public static GroundRelief Clay => new GroundRelief { Facets = 0.075f, FacetsPerMeter = 1.1f, Bedded = 0.7f };
        public static GroundRelief Rock => new GroundRelief { Facets = 0.11f, FacetsPerMeter = 1.5f, Broken = 0.25f };
        /// <summary>Poured or slid ground, whatever it is of.</summary>
        public static GroundRelief Spoil => new GroundRelief { Lumps = 0.04f, LumpsPerMeter = 1.9f, Broken = 0.3f };
    }

    /// <summary>
    /// The ground as the eye sees it, made from the ground as bodies touch it. <see cref="SurfaceNetsJob"/> draws one
    /// vertex a cell: faces half a metre wide, whose straight edges show in every silhouette and shadow, lit by the
    /// density's gradient, which is not the shape drawn. This job reads those meshes and writes finer ones to draw:
    ///   • lit by the normals of the drawn faces themselves;
    ///   • dug ground split <see cref="Levels"/> × as fine, along the curve its corners' normals give (a PN triangle);
    ///   • roughened by what the ground is made of (<see cref="GroundRelief"/>).
    /// The collider, the grains and all that asks where the ground is keep the coarse mesh; the drawn one never leaves it by
    /// more than <see cref="MostOff"/>. Ground never touched (<see cref="Intact"/>) is not split at all.
    ///
    /// No cracks: all is worked out in the grid's space from the ends of an edge alone, so the two chunks that share an
    /// edge get the same points to the last bit; where their levels differ, both draw the edge at the lower one (the
    /// finer side's spare points fall together with their neighbours and their faces vanish).
    ///
    /// A change is not seen in the frame it is drawn in: what stands on the screen stays there, and moves from there. Each face stands for an edge of the
    /// grid, so it is known again (<see cref="Drawn"/>): one that was drawn before and still is sets out from its very points; one that has gone stays a while, and
    /// sinks under the new ground; one that has come starts under the old (TerrainCarry.cs). (Drawn at once where they belong, with the curve and the relief of
    /// the new shape, the edges and faces of a pit leapt by centimetres at every bite, their light too: a pit trembled as long as somebody dug in it.)
    ///
    /// A chunk is drawn anew for the few faces a bite changes: the rest are as they were. So what was drawn says what it was made of too (<see cref="Keep"/>), and a face
    /// whose corners are still the same ones is not worked out again but copied, with the way it is on — to the last bit what it would have come to.
    ///
    /// The vertex colour's g and b carry the normal before the relief (<see cref="TerrainEase.PackNormal"/>): the one to pick
    /// a photo's projection by — by the faces, stones were cut off along the triangles' edges.
    /// </summary>
    [BurstCompile]
    public unsafe partial struct TerrainRefineJob : IJobParallelFor
    {
        /// <summary>The farthest the curve bows from the coarse face, and the highest the relief (m).</summary>
        public const float MostBow = 0.06f, MostRelief = 0.05f;
        // (Both before they are drawn in together: see Near.)
        /// <summary>The farthest the drawn ground is from the coarse mesh (m).</summary>
        public const float MostOff = 0.03f;

        [ReadOnly] public Mesh.MeshDataArray Input;
        public Mesh.MeshDataArray Output;
        /// <summary>First cell of each chunk of the batch.</summary>
        [ReadOnly] public NativeArray<int3> ChunkOrigins;
        /// <summary><see cref="VoxelGrid.NativeVertex"/>, as the coarse meshes were just drawn.</summary>
        [ReadOnly] public NativeArray<int> Vertex;
        /// <summary>Per column (z * SizeX + x): 1 where the ground's surface was never touched.</summary>
        [ReadOnly] public NativeArray<byte> Intact;
        /// <summary>Per column: how high (cells) the untouched surface is. Ground well under it was dug, whatever grows over it.</summary>
        [ReadOnly] public NativeArray<float> Surface;
        /// <summary>Per chunk of the whole world ((y * ChunksZ + z) * ChunksX + x): 1, 2 or 4 — how fine its dug ground is split.</summary>
        [ReadOnly] public NativeArray<byte> Levels;
        [ReadOnly] internal NativeArray<uint> ReliefPoints;
        [ReadOnly] internal NativeArray<int> BlockOf;
        internal uint ReliefKey;
        /// <summary>The relief of the 8 materials (the weights' layers), and last of loose ground.</summary>
        public ReliefTable Reliefs
        {
            set
            {
                ReliefPoints = value.Points;
                BlockOf = value.BlockOf;
                ReliefKey = value.Key;
            }
        }

        public int SizeX, SizeY, SizeZ, ChunkSize, ChunksX, ChunksY, ChunksZ;
        public float VoxelSize;
        /// <summary>How strong the relief is (1 as given, 0 none).</summary>
        public float Relief;
        /// <summary>
        /// The meshes the ground is drawn with until now (as this job wrote them; before the new ones are applied): of the chunks of the batch and of those
        /// round them. One mesh of any kind if nothing is to ease.
        /// </summary>
        [ReadOnly] public Mesh.MeshDataArray Drawn;
        /// <summary>
        /// Per chunk of the batch × <see cref="TerrainEaseHistory.Around"/> (<see cref="TerrainEaseHistory.AroundIndex"/>): which of <see cref="Drawn"/> is that
        /// of the chunk there, or -1 — nothing is known of it. A chunk of which nothing is known itself is drawn at its new shape at once.
        /// </summary>
        [ReadOnly] public NativeArray<int> DrawnAround;
        /// <summary>The ease clock now (<see cref="TerrainEase.Clock"/>).</summary>
        public float Now;
        /// <summary>The grid's own (<see cref="VoxelGrid.NativeDensity"/> …), as the coarse meshes were just built from it: what a face that has gone sinks under.</summary>
        [ReadOnly] public NativeArray<byte> Density, Material, Loose;
        /// <summary>
        /// Per chunk of the batch: how many of the mesh's indices draw the ground as it is. Those behind them, if there are more, draw ground that is no more, on its
        /// way out of sight: <see cref="GoneSeconds"/> later it lies under the rest, and the sub mesh may be cut down to these.
        /// </summary>
        [NativeDisableParallelForRestriction] public NativeArray<int> Whole;
        /// <summary>
        /// (May be left out.) Per chunk of the batch: how many of its faces are drawn in fours for a while only — they were split until now, or are cut the other way from now on. Drawn once more,
        /// <see cref="TurnedSeconds"/> later, they are two triangles again, and nothing of it is seen. A chunk that isn't stays as it is, a little dearer, until its ground changes.
        /// </summary>
        [NativeDisableContainerSafetyRestriction] public NativeArray<int> Turning;

        [NativeDisableParallelForRestriction] public NativeArray<float3x2> Bounds;
        /// <summary>1 where the chunk holds dug ground: only then does its level change what it draws.</summary>
        [NativeDisableParallelForRestriction] public NativeArray<byte> Dug;

        /// <summary>(For the tests.) Per chunk of the batch: how many of its faces were just as they had been, and only copied.</summary>
        [NativeDisableContainerSafetyRestriction] internal NativeArray<int> Copies;

        private int Idx(int3 c) => (c.y * SizeZ + c.z) * SizeX + c.x;

        private bool Has(int3 c) => math.all(c >= 0) && c.x < SizeX && c.y < SizeY && c.z < SizeZ && Vertex[Idx(c)] != VoxelGrid.NoVertex;

        private float3 At(int3 c) => VoxelGrid.UnpackVertex(Vertex[Idx(c)], c.x, c.y, c.z);

        public void Execute(int index)
        {
            var md = Input[index];
            var n = md.vertexCount;
            var around = stackalloc Was[TerrainEaseHistory.Around];
            for (var i = 0; i < TerrainEaseHistory.Around; i++) around[i] = default;
            var m = new Making { Around = around, First = ChunkOrigins[index], Origin = (float3)ChunkOrigins[index] * VoxelSize, Index = index };
            m.Own = Near(ref m, int3.zero);
            var known = m.Own->State != Known.Nothing;
            m.Begin(math.max(n * 2, m.Own->Count) + 64, math.max(n * 8, m.Own->Drawn) + 64, n);
            byte anyDug = 0;
            if (n > 0)
            {
                var coarse = md.GetIndexData<int>();
                if (!Corners(ref m, md.GetVertexData<TerrainVertex>(), out anyDug))
                {
                    AsItCame(ref m, md.GetVertexData<TerrainVertex>(), coarse);
                    Dress(ref m, false);
                    Dug[index] = anyDug;
                    Whole[index] = m.Tris.Length;
                    if (Turning.IsCreated) Turning[index] = 0;
                    if (Copies.IsCreated) Copies[index] = -1;
                    Write(ref m, Output[index], m.Tris.Length);
                    return;
                }

                var skirts = Split(ref m, (int*)coarse.GetUnsafeReadOnlyPtr(), coarse.Length, anyDug != 0 ? math.max((int)Levels[ChunkOf(m.First)], 1) : 1);
                Dress(ref m, anyDug != 0);
                m.Faces.Add(new int2(int.MaxValue, m.Tris.Length));
                m.Tris.AddRange((int*)coarse.GetUnsafeReadOnlyPtr() + skirts, coarse.Length - skirts);
            }
            else
            {
                m.Faces.Add(new int2(int.MaxValue, 0));
                for (var o = 0; o < m.Own->FaceCount; o++) m.Went.Add(o);
            }

            if (n == 0 && Turning.IsCreated) Turning[index] = 0;
            Dug[index] = anyDug;
            Whole[index] = m.Tris.Length;
            if (known) SetOut(ref m);
            m.Gone.Add(new int4(int.MaxValue, m.Tris.Length, 0, 0));
            var drawn = m.Tris.Length;
            if (m.Count > 0) Keep(ref m);
            Write(ref m, Output[index], drawn);
        }

        /// <summary>Writes the mesh: its vertices back in the chunk's own space.</summary>
        private void Write(ref Making m, Mesh.MeshData output, int drawn)
        {
            var attrs = new NativeArray<VertexAttributeDescriptor>(9, Allocator.Temp);
            attrs[0] = new VertexAttributeDescriptor(VertexAttribute.Position, VertexAttributeFormat.Float32, 3);
            attrs[1] = new VertexAttributeDescriptor(VertexAttribute.Normal, VertexAttributeFormat.Float32, 3);
            attrs[2] = new VertexAttributeDescriptor(VertexAttribute.Color, VertexAttributeFormat.UNorm8, 4);
            attrs[3] = new VertexAttributeDescriptor(VertexAttribute.TexCoord0, VertexAttributeFormat.Float32, 4);
            attrs[4] = new VertexAttributeDescriptor(VertexAttribute.TexCoord1, VertexAttributeFormat.Float32, 4);
            attrs[5] = new VertexAttributeDescriptor(VertexAttribute.TexCoord2, VertexAttributeFormat.Float32, 4, 1);
            attrs[6] = new VertexAttributeDescriptor(VertexAttribute.TexCoord3, VertexAttributeFormat.Float32, 4, 1);
            attrs[7] = new VertexAttributeDescriptor(VertexAttribute.TexCoord4, VertexAttributeFormat.Float32, 4, 1);
            attrs[8] = new VertexAttributeDescriptor(VertexAttribute.TexCoord5, VertexAttributeFormat.Float32, 4, 1);
            output.SetVertexBufferParams(m.Count, attrs);
            output.SetIndexBufferParams(m.Count > 0 ? m.Tris.Length : 0, IndexFormat.UInt32);
            float4 lo = 0f, hi = 0f;
            if (m.Count > 0)
            {
                lo = float.MaxValue;
                hi = float.MinValue;
                var origin = new float4(m.Origin, 0f);
                var verts = (TerrainVertex*)output.GetVertexData<TerrainVertex>().GetUnsafePtr();
                var eases = (TerrainEaseVertex*)output.GetVertexData<TerrainEaseVertex>(1).GetUnsafePtr();
                for (var i = 0; i < m.Count; i++)
                {
                    var at = new float4(m.Verts[i].Position - m.Origin, 0f);
                    var from = m.Eases[i].From - origin;
                    verts[i] = m.Verts[i];
                    verts[i].Position = at.xyz;
                    eases[i] = m.Eases[i];
                    eases[i].From = from;
                    from = math.select(at, from, from.w > TerrainEase.LongAgo);
                    lo = math.min(lo, math.min(at, from));
                    hi = math.max(hi, math.max(at, from));
                }

                UnsafeUtility.MemCpy(output.GetIndexData<int>().GetUnsafePtr(), m.Tris.Ptr, m.Tris.Length * (long)sizeof(int));
            }

            output.subMeshCount = 1;
            output.SetSubMesh(0, new SubMeshDescriptor(0, drawn) { bounds = new Bounds((lo.xyz + hi.xyz) * 0.5f, hi.xyz - lo.xyz), vertexCount = m.Count },
                MeshUpdateFlags.DontValidateIndices | MeshUpdateFlags.DontNotifyMeshUsers | MeshUpdateFlags.DontRecalculateBounds);
            Bounds[m.Index] = new float3x2(lo.xyz, hi.xyz);
        }

        private int ChunkOf(int3 cell)
        {
            var c = cell / ChunkSize;
            return (c.y * ChunksZ + c.z) * ChunksX + c.x;
        }

        // ---------------------------------------------------------------- the corners

        /// <summary>
        /// The coarse vertices, moved to the grid's space and lit by the faces round them (<see cref="Smooth"/>); for each, whether its cell was dug, which
        /// of the chunk's sides it lies on (bits 0–2: the cells before it, 3–5: its last), and whether it is still the one that was drawn. They come in the mesher's order.
        /// No, if the mesh does not go with the cells before the chunk, which are its neighbours' (<see cref="AsItCame"/>).
        /// </summary>
        private bool Corners(ref Making m, NativeArray<TerrainVertex> mesh, out byte any)
        {
            var vertex = (int*)Vertex.GetUnsafeReadOnlyPtr();
            int3 first = m.First, lo = math.max(first - 1, 0), hi = math.min(first + ChunkSize, new int3(SizeX, SizeY, SizeZ) - 1);
            int side = ChunkSize + 2, up = SizeZ * SizeX;
            var slots = m.Slots = Room<int>(side * side * side);
            for (var y = lo.y; y <= hi.y; y++)
            for (var z = lo.z; z <= hi.z; z++)
            {
                var row = vertex + (y * SizeZ + z) * SizeX;
                var slot = slots + ((y - first.y + 1) * side + z - first.z + 1) * side - first.x + 1;
                for (var x = lo.x; x <= hi.x; x++)
                {
                    if (x + 3 <= hi.x && math.all(*(int4*)(row + x) == VoxelGrid.NoVertex))
                    {
                        x += 3;
                        continue;
                    }

                    if (row[x] == VoxelGrid.NoVertex) continue;
                    slot[x] = m.Cells.Length;
                    m.Cells.Add(new int4(x, y, z, row[x]));
                }
            }

            // Each face lights the four vertices it joins: its normal is worked out once.
            var steps = new int3(1, up, SizeX);
            var faces = m.Lit = Room<float3>(m.Cells.Length * 3);
            for (var i = 0; i < m.Cells.Length; i++)
            {
                var c = m.Cells.Ptr[i];
                if ((c.w & VoxelGrid.Edges) == 0) continue;
                var at = vertex + (c.y * SizeZ + c.z) * SizeX + c.x;
                for (var axis = 0; axis < 3; axis++)
                {
                    if ((c.w & (VoxelGrid.EdgeX << axis)) == 0) continue;
                    int u = (axis + 1) % 3, w = (axis + 2) % 3;
                    var n = float3.zero;
                    if (c[u] > 0 && c[w] > 0)
                    {
                        // (The four cells round the edge that starts at sample p along the axis.)
                        int a = at[-steps[u] - steps[w]], b = at[-steps[w]], d = at[-steps[u]];
                        if (a != VoxelGrid.NoVertex && b != VoxelGrid.NoVertex && d != VoxelGrid.NoVertex)
                        {
                            int3 pa = c.xyz, pb = c.xyz, pd = c.xyz;
                            pa[u]--;
                            pa[w]--;
                            pb[w]--;
                            pd[u]--;
                            n = math.cross(Unpacked(c.w, c.xyz) - Unpacked(a, pa), Unpacked(d, pd) - Unpacked(b, pb));
                            if ((c.w & VoxelGrid.CornerSolid) == 0) n = -n;
                        }
                    }

                    faces[i * 3 + axis] = n;
                }
            }

            var verts = (TerrainVertex*)mesh.GetUnsafeReadOnlyPtr();
            var columns = Columns(first);
            int3 end = math.min(first + ChunkSize, new int3(SizeX, SizeY, SizeZ) - 1);
            int vertices = mesh.Length, next = 0;
            m.VertexOf = Room<int>(m.Cells.Length);
            UnsafeUtility.MemSet(m.VertexOf, 0xFF, m.Cells.Length * (long)sizeof(int));
            any = 0;
            for (var i = 0; i < m.Cells.Length; i++)
            {
                var c = m.Cells.Ptr[i];
                if (math.any(c.xyz >= end)) continue; // (the next chunk's)
                // (At the world's rim a second vertex of the cell hangs the ground's skirt.)
                var copies = SurfaceRelax.BorderFlange(c.x, c.z, SizeX, SizeZ).y != 0f ? 2 : 1;
                if (next + copies > vertices || (math.any(c.xyz < first) && !IsOf(c, verts[next].Position + m.Origin))) return Strays(ref m, end, out any);
                var at = vertex + (c.y * SizeZ + c.z) * SizeX + c.x;
                var slot = slots + ((c.y - first.y + 1) * side + c.z - first.z + 1) * side + c.x - first.x + 1;
                // (The faces in the order Smooth goes through them: across x, y and z, and of each the four that have the vertex.)
                var sum = float3.zero;
                int vx = at[1], vy = at[up], vz = at[SizeX];
                Lit(ref sum, faces, slot, c.w, vy, vz, at[up + SizeX], side * side, side, 0);
                Lit(ref sum, faces, slot, c.w, vz, vx, at[SizeX + 1], side, 1, 1);
                Lit(ref sum, faces, slot, c.w, vx, vy, at[up + 1], 1, side * side, 2);
                var normal = Smoothed(sum, verts[next].Normal);
                var split = (byte)(IsDug(c.xyz) ? 1 : 0);
                any |= split;
                var sides = (c.x < first.x ? 1 : 0) | (c.y < first.y ? 2 : 0) | (c.z < first.z ? 4 : 0)
                            | (c.x == first.x + ChunkSize - 1 ? 8 : 0) | (c.y == first.y + ChunkSize - 1 ? 16 : 0) | (c.z == first.z + ChunkSize - 1 ? 32 : 0);
                int cell = ((c.y - first.y + 1) * side + c.z - first.z + 1) * side + c.x - first.x + 1, near = c.x - first.x + 1;
                var column = columns + c.z - first.z + 1;
                var touched = (uint)(((column[0] >> near) & 15) | ((column[1] >> near) & 15) << 4 | ((column[2] >> near) & 15) << 8 | ((column[3] >> near) & 15) << 12) | (uint)split << 16;
                m.VertexOf[i] = next;
                for (var k = 0; k < copies; k++, next++)
                {
                    var v = verts[next];
                    v.Normal = normal;
                    v.Position += m.Origin; // (exact: the mesher took the origin off the same number)
                    m.Verts[next] = v;
                    m.BareAt[next] = v.Position;
                    m.BareLit[next] = normal;
                    m.Sides[next] = (byte)sides;
                    m.Dug[next] = split;
                    m.Bare[next] = MarkOf(v, cell, touched);
                }
            }

            if (next != vertices) return Strays(ref m, end, out any);
            m.Count = next;
            for (var i = 0; i < next; i++) m.Blank(i);
            KnowAgain(ref m, any != 0);
            return true;
        }

        /// <summary>
        /// Whether a vertex of the mesh (grid space, metres) can be the one that stands in <see cref="Vertex"/> for its cell. (A neighbour that was not meshed since something near it changed a hair has
        /// it a hair off, and it is still the one; a quarter of a cell off, it is another's.)
        /// </summary>
        private bool IsOf(int4 cell, float3 at) => math.cmax(math.abs(at / VoxelSize - Unpacked(cell.w, cell.xyz))) < 0.25f;

        /// <summary>The mesh and the cells it was to be found by do not go together: all that can be told of it is whether any of its ground was dug.</summary>
        private bool Strays(ref Making m, int3 end, out byte any)
        {
            any = 0;
            for (var i = 0; i < m.Cells.Length && any == 0; i++)
                if (math.all(m.Cells.Ptr[i].xyz < end) && IsDug(m.Cells.Ptr[i].xyz)) any = 1;
            return false;
        }

        /// <summary>
        /// The mesher's mesh just as it came, neither split nor on its way from anywhere. It holds the cells before the chunk too, and where those belong to chunks that are not meshed yet, or not since
        /// somebody dug there, nothing can be found by them. Drawn once more when they are, it is as fine as any.
        /// </summary>
        private void AsItCame(ref Making m, NativeArray<TerrainVertex> mesh, NativeArray<int> coarse)
        {
            m.Count = mesh.Length;
            for (var i = 0; i < m.Count; i++)
            {
                var v = mesh[i];
                v.Position += m.Origin;
                m.Verts[i] = v;
                m.Blank(i);
            }

            m.Tris.AddRange(coarse.GetUnsafeReadOnlyPtr(), coarse.Length);
        }

        /// <summary>The mesher's vertex in a cell, if this chunk draws one there; -1 else.</summary>
        private int CornerIn(in Making m, int3 c)
        {
            var at = c - m.First + 1;
            if (math.any(at < 0) || math.any(at > ChunkSize) || !Has(c) || m.Slots == null) return -1;
            var side = ChunkSize + 2;
            return m.VertexOf[m.Slots[(at.y * side + at.z) * side + at.x]];
        }

        private static T* Room<T>(int length) where T : unmanaged =>
            (T*)UnsafeUtility.Malloc(math.max(length, 1) * (long)sizeof(T), UnsafeUtility.AlignOf<T>(), Allocator.Temp);

        private static float3 Unpacked(int packed, int3 c) => VoxelGrid.UnpackVertex(packed, c.x, c.y, c.z);

        /// <summary>Adds the normals of the faces across an axis that have a cell's vertex: those round the edges from its sample, from the next ones along the two other axes, and from the one across.</summary>
        private static void Lit(ref float3 sum, float3* faces, int* slot, int own, int first, int second, int both, int a, int b, int axis)
        {
            var edge = VoxelGrid.EdgeX << axis;
            if ((own & edge) != 0) sum += faces[*slot * 3 + axis];
            if ((first & edge) != 0) sum += faces[slot[a] * 3 + axis];
            if ((second & edge) != 0) sum += faces[slot[b] * 3 + axis];
            if ((both & edge) != 0) sum += faces[slot[a + b] * 3 + axis];
        }

        /// <summary>The area-weighted normal of the faces drawn round the vertex of a cell, from the grid's own record of them.</summary>
        private float3 Smooth(int3 c, float3 fallback)
        {
            var sum = float3.zero;
            for (var axis = 0; axis < 3; axis++)
            {
                int u = (axis + 1) % 3, w = (axis + 2) % 3;
                for (var k = 0; k < 4; k++)
                {
                    var p = c;
                    p[u] += k & 1;
                    p[w] += k >> 1;
                    if (math.any(p < 0) || p.x >= SizeX || p.y >= SizeY || p.z >= SizeZ) continue;
                    var v = Vertex[Idx(p)];
                    if ((v & (VoxelGrid.EdgeX << axis)) == 0) continue;
                    // The four cells round the edge that starts at sample p along the axis.
                    int3 a = p, b = p, d = p;
                    a[u] -= 1; a[w] -= 1;
                    b[w] -= 1;
                    d[u] -= 1;
                    if (!Has(a) || !Has(b) || !Has(p) || !Has(d)) continue;
                    var n = math.cross(At(p) - At(a), At(d) - At(b));
                    sum += (v & VoxelGrid.CornerSolid) != 0 ? n : -n;
                }
            }

            return Smoothed(sum, fallback);
        }

        private static float3 Smoothed(float3 sum, float3 fallback)
        {
            if (math.lengthsq(sum) < 1e-8f) return fallback;
            sum = math.normalize(sum);
            var along = math.dot(sum, fallback);
            return along > 0.2f ? sum : math.normalizesafe(math.lerp(fallback, sum, math.saturate(along * 5f)), fallback);
        }

        // ---------------------------------------------------------------- what is still as it was

        /// <summary>
        /// A coarse vertex by which the next redraw knows whether it is the same one: its cell (from the one before the chunk's first, 16 bits), and 48 bits that any change of it changes — of the vertex
        /// itself (its light says where those round it are), of whether it was dug, and of the turf in the columns round it (<see cref="DugAt"/>).
        /// </summary>
        private static int2 MarkOf(TerrainVertex v, int cell, uint more)
        {
            var w = (uint4*)&v; // (60 bytes)
            var h = Stirred(Stirred(Stirred(Stirred(new uint4(0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F), w[0]), w[1]), w[2]), new uint4(*(uint3*)(w + 3), more));
            h = Stirred(Stirred(h, h.yzwx), h.zwxy);
            return new int2(cell | (int)(h.x & 0xFFFF0000), (int)(h.y ^ h.z));
        }

        private static uint4 Stirred(uint4 h, uint4 w)
        {
            h = (h ^ w) * 0xCC9E2D51;
            return h ^ (h >> 15);
        }

        /// <summary>Which of the corners are still those that were drawn: none if anything they were all drawn by has changed (or a mark has no room for so many cells). Both lists go by the cell.</summary>
        private void KnowAgain(ref Making m, bool anyDug)
        {
            m.Header = Header(m.First, anyDug);
            int there = m.Own->State == Known.Shown && ChunkSize <= 38 && math.all(m.Own->Header == m.Header) ? m.Own->BareCount : 0, old = 0;
            for (var i = 0; i < m.Count; i++)
            {
                var mark = m.Bare[i];
                while (old < there && (m.Own->Bare[old].x & 0xFFFF) < (mark.x & 0xFFFF)) old++;
                var same = old < there && math.all(m.Own->Bare[old] == mark);
                m.Same[i] = (byte)(same ? 1 : 0);
                if (same) old++;
            }
        }

        /// <summary>What all of a chunk is drawn by: how fine it and those round it are, whether any of it was dug, how strong the relief is and which, and where the untouched surface was.</summary>
        private uint4 Header(int3 first, bool anyDug)
        {
            var levels = new uint2(0, anyDug ? 1u << 31 : 0u); // (two bits a chunk: 54)
            var chunk = first / ChunkSize;
            for (var k = 0; k < 27; k++)
            {
                var c = chunk + new int3(k % 3, k / 9, k / 3 % 3) - 1;
                var level = math.any(c < 0) || c.x >= ChunksX || c.y >= ChunksY || c.z >= ChunksZ ? 3u : (uint)Levels[(c.y * ChunksZ + c.z) * ChunksX + c.x] >> 1;
                levels[k >> 4] |= level << ((k & 15) * 2);
            }

            var h = new uint4(1);
            for (var z = first.z - 2; z <= first.z + ChunkSize + 1; z++)
            for (var x = first.x - 2; x <= first.x + ChunkSize + 1; x += 4)
                h = Stirred(h, math.asuint(new float4(Top(x, z), Top(x + 1, z), Top(x + 2, z), Top(x + 3, z))));
            h = Stirred(Stirred(h, h.yzwx), h.zwxy);
            return new uint4(levels, math.asuint(Relief) ^ ReliefKey, h.x ^ h.y);
        }

        /// <summary>Per row of columns, from two before the chunk's first to one after its last (and likewise along it): which were never touched, a bit each.</summary>
        private ulong* Columns(int3 first)
        {
            var wide = ChunkSize + 4;
            var rows = Room<ulong>(wide);
            for (var z = 0; z < wide; z++)
            {
                var bits = 0ul;
                for (var x = 0; x < wide; x++) bits |= (Column(first.x + x - 2, first.z + z - 2) != 0f ? 1ul : 0ul) << x;
                rows[z] = bits;
            }

            return rows;
        }

        /// <summary>
        /// How fine an edge is drawn: not split where neither end was dug, else at the lowest level of the chunks that draw
        /// it — a chunk draws the cells before it too, so an edge lying wholly on a side is its neighbour's as well.
        /// </summary>
        private int EdgeLevel(int a, int b, byte* dug, byte* sides, int3 chunk, int level)
        {
            if ((dug[a] | dug[b]) == 0) return 1;
            int side = sides[a] & sides[b];
            if (side == 0) return level;
            var lo = chunk - new int3(side & 1, (side >> 1) & 1, (side >> 2) & 1);
            var hi = chunk + new int3((side >> 3) & 1, (side >> 4) & 1, (side >> 5) & 1);
            lo = math.max(lo, 0);
            hi = math.min(hi, new int3(ChunksX, ChunksY, ChunksZ) - 1);
            for (var y = lo.y; y <= hi.y; y++)
            for (var z = lo.z; z <= hi.z; z++)
            for (var x = lo.x; x <= hi.x; x++) level = math.min(level, Levels[(y * ChunksZ + z) * ChunksX + x]);
            return math.max(level, 1);
        }

        // ---------------------------------------------------------------- the faces
        // A face is that of an edge of the grid: the four cells round the edge that starts at sample p along an axis (a = p − u − w, b = p − w, c = p,
        // d = p − u, with u and w the next axes and the ones after), cut into two triangles by the mesher (VoxelGrid.QuadCut). It is drawn as a lattice of
        // level × level squares, from a along i to b and along j to d, always cut the same way: along both of its diagonals. So whichever of them the mesher
        // cuts it by — that may change with every bite — the lattice holds that crease, and its points and triangles are the same ones.

        /// <summary>What is known of a face: which it is (the cell of p in its chunk × 3 + the axis), whether the ground is at p's end of the edge, and how the mesher cut and wound it.</summary>
        private const int OtherCut = 1, FirstAsGiven = 2, SecondAsGiven = 4, Low = 8, FaceShift = 4;

        /// <summary>The square (s, t) of a face's lattice is cut from its b to its d, not from its a to its c.</summary>
        private static bool CutAcross(int face, int level, int s, int t) => level == 1 ? (face & OtherCut) != 0 : s + t == level - 1;

        /// <summary>Which way round a triangle of the lattice is wound: as the coarse one it lies in.</summary>
        private static bool AsGiven(int face, int level, int s, int t, bool second)
        {
            var side = (face & OtherCut) != 0 ? s + t - (level - 1) : t - s;
            return (face & ((side == 0 ? second : side > 0) ? SecondAsGiven : FirstAsGiven)) != 0;
        }

        /// <summary>
        /// The triangles of a face, two a square: the first begins at the square's a, the second at its c (<see cref="Lattice"/> goes by that). Points of a side
        /// drawn coarser fall together, and their triangles vanish.
        /// </summary>
        private static void Emit(ref UnsafeList<int> tris, int* grid, int face, int level)
        {
            var first = tris.Length;
            tris.Resize(first + level * level * 6);
            var to = tris.Ptr + first;
            var stride = level + 1;
            for (var s = 0; s < level; s++)
            for (var t = 0; t < level; t++, to += 6)
            {
                var at = grid + s * stride + t;
                int a = at[0], b = at[stride], c = at[stride + 1], d = at[1];
                var across = CutAcross(face, level, s, t);
                Triangle(to, a, b, across ? d : c, AsGiven(face, level, s, t, false));
                Triangle(to + 3, c, d, across ? b : a, AsGiven(face, level, s, t, true));
            }
        }

        private static void Triangle(int* to, int p, int q, int r, bool asGiven)
        {
            to[0] = p;
            to[1] = asGiven ? q : r;
            to[2] = asGiven ? r : q;
        }

        /// <summary>The point (i, j) of a face's lattice, read back from its triangles (<see cref="Emit"/>).</summary>
        private static int Lattice(int* index, int2 face, int level, int i, int j)
        {
            if (i < level && j < level) return index[face.y + (i * level + j) * 6];
            if (i > 0 && j > 0) return index[face.y + ((i - 1) * level + j - 1) * 6 + 3];
            // (b and d: no square's a or c.)
            return i > 0
                ? index[face.y + (level - 1) * level * 6 + (AsGiven(face.x, level, level - 1, 0, false) ? 1 : 2)]
                : index[face.y + (level - 1) * 6 + 3 + (AsGiven(face.x, level, 0, level - 1, true) ? 1 : 2)];
        }

        /// <summary>
        /// Draws the mesher's faces, each at its level, and lists them; returns where in <paramref name="coarse"/> the skirts of the world's rim begin.
        /// (The mesher goes through the chunk's cells and their axes in this very order, six indices a face.) What was drawn until now stands in the same order: of each face it is
        /// told which that was (<see cref="Making.Old"/>), and one that is still as it was is copied.
        /// </summary>
        private int Split(ref Making m, int* coarse, int indices, int finest)
        {
            m.Edges = new EdgeList(m.Count);
            ref var edges = ref m.Edges;
            var grid = stackalloc int[25];
            int3 first = m.First, chunk = first / ChunkSize;
            var own = m.Own;
            int at = 0, o = 0, copies = 0, turns = 0;
            for (var i = 0; i < m.Cells.Length; i++)
            {
                var c = m.Cells.Ptr[i];
                if ((c.w & VoxelGrid.Edges) == 0 || math.any(c.xyz < first) || math.any(c.xyz >= first + ChunkSize)) continue;
                var cell = ((c.y - first.y) * ChunkSize + c.z - first.z) * ChunkSize + c.x - first.x;
                for (var axis = 0; axis < 3; axis++)
                {
                    if ((c.w & (VoxelGrid.EdgeX << axis)) == 0 || at + 6 > indices) continue;
                    var face = Decoded(coarse + at, out var corners) | ((cell * 3 + axis) << FaceShift) | ((c.w & VoxelGrid.CornerSolid) != 0 ? Low : 0);
                    at += 6;
                    while (o < own->FaceCount && own->Faces[o].x >> FaceShift < face >> FaceShift) m.Went.Add(o++);
                    var old = o < own->FaceCount && own->Faces[o].x >> FaceShift == face >> FaceShift ? o++ : -1;
                    if (old >= 0 && ((own->Faces[old].x ^ face) & Low) != 0)
                    {
                        m.Went.Add(old); // (it looks the other way: another one)
                        old = -1;
                    }

                    m.Faces.Add(new int2(face, m.Tris.Length));
                    int a = corners.x, b = corners.y, cc = corners.z, d = corners.w;
                    var level = (m.Dug[a] | m.Dug[b] | m.Dug[cc] | m.Dug[d]) == 0 ? 1 : finest;
                    var stays = false;
                    var turning = level == 1 && old >= 0 && IsTurning(ref m, old, face, out stays);
                    if (turning)
                    {
                        turns += stays ? 0 : 1;
                        level = 2;
                    }

                    var same = old >= 0 && own->Faces[old].x == face && (m.Same[a] & m.Same[b] & m.Same[cc] & m.Same[d]) != 0 && LevelOf(own->Faces, old) == level;
                    if (same && Copied(ref m, ref edges, old, face, level, corners, chunk, finest))
                    {
                        copies++;
                        continue;
                    }

                    m.Old.Add(old);
                    if (level == 1)
                    {
                        grid[0] = a; grid[2] = b; grid[3] = cc; grid[1] = d;
                        Emit(ref m.Tris, grid, face, 1);
                        continue;
                    }

                    Sides(ref m, ref edges, corners, level, chunk, finest, false, grid);
                    Inside(ref m, corners, face, level, grid);
                    if (turning) m.Middles.Add((face & OtherCut) != 0 ? new int3(grid[4], b, d) : new int3(grid[4], a, cc));
                    Emit(ref m.Tris, grid, face, level);
                }
            }

            while (o < own->FaceCount) m.Went.Add(o++);
            if (Copies.IsCreated) Copies[m.Index] = copies;
            if (Turning.IsCreated) Turning[m.Index] = turns;
            return at;
        }

        /// <summary>A face's corners a, b, c, d from the mesher's two triangles, and how it cut and wound them. (As wound (a, b, c) and (a, c, d), or cut the other way (a, b, d) and (b, c, d); a triangle turned round has its last two changed over.)</summary>
        private static int Decoded(int* i, out int4 corners)
        {
            int a = i[0], b, c, d, p = i[1], q = i[2], r = i[3], s = i[4], t = i[5];
            int face;
            if (r == a)
            {
                c = p == s || p == t ? p : q;
                b = p == c ? q : p;
                d = s == c ? t : s;
                face = 0;
            }
            else
            {
                b = r;
                d = p == b ? q : p;
                c = s == d ? t : s;
                face = OtherCut;
            }

            corners = new int4(a, b, c, d);
            return face | (p == b ? FirstAsGiven : 0) | (s == c ? SecondAsGiven : 0);
        }

        /// <summary>
        /// Draws a face that is still just as it was: its points are those it was drawn with, on the way they are on. What they look like is copied later (<see cref="Dress(ref Making, bool)"/>), as others may be drawn from
        /// its corners yet. False: some of them have only just come (<see cref="TerrainEase.Came"/>), and it is to be worked out.
        /// </summary>
        private bool Copied(ref Making m, ref EdgeList edges, int old, int face, int level, int4 corners, int3 chunk, int finest)
        {
            int* grid = stackalloc int[25], were = stackalloc int[25];
            var own = m.Own;
            var points = (level + 1) * (level + 1);
            Read(own->Index, own->Faces[old], level, were);
            for (var i = 0; i < points; i++)
                if (math.lengthsq(own->Verts[were[i]].Normal) < 0.25f) return false;
            if (level == 1)
            {
                grid[0] = corners.x; grid[2] = corners.y; grid[3] = corners.z; grid[1] = corners.w;
            }
            else
            {
                Sides(ref m, ref edges, corners, level, chunk, finest, true, grid);
                for (var i = 1; i < level; i++)
                for (var j = 1; j < level; j++) grid[i * (level + 1) + j] = m.Add();
            }

            var settled = true;
            for (var i = 0; i < points; i++)
            {
                int id = grid[i], key = Key(ref m, own, were[i]);
                if (m.Of[id] < 0)
                {
                    m.Of[id] = key;
                    m.Next[id] = Last;
                }
                else settled &= m.Of[id] == key; // (it has set out from elsewhere for the face beside it: see SetOut)
            }

            m.Old.Add(settled ? Settled : old);
            Emit(ref m.Tris, grid, face, level);
            return true;
        }

        /// <summary>
        /// Whether a face that is not split was cut the other way until now, or split, or is still on its way from that. Two triangles cannot show both creases: it is drawn in fours for a while,
        /// with a point in its middle, which comes to lie where the two triangles meet (<see cref="Making.Middles"/>).
        /// <paramref name="stays"/>: over a sharp edge the light between its ends runs another way in fours than in two triangles, by as much as 16°. The few of those stay as they are.
        /// </summary>
        private bool IsTurning(ref Making m, int at, int face, out bool stays)
        {
            stays = false;
            var was = m.Own;
            var old = was->Faces[at];
            if (((old.x ^ face) & OtherCut) != 0) return true;
            var level = LevelOf(was->Faces, at);
            if (level == 1) return false;
            var across = (old.x & OtherCut) != 0;
            Point* one = Drawing(ref m, was, Lattice(was->Index, old, level, across ? level : 0, 0)), two = Drawing(ref m, was, Lattice(was->Index, old, level, across ? 0 : level, level)),
                middle = Drawing(ref m, was, Lattice(was->Index, old, level, level / 2, level / 2));
            float3 a = math.normalizesafe(one->Light), b = math.normalizesafe(two->Light);
            if (math.distancesq(middle->At, (one->At + two->At) * 0.5f) > 1e-6f || math.dot(math.normalizesafe(middle->Light), math.normalizesafe(a + b)) < 0.9998f) return true; // (1 mm, 1°)
            stays = math.dot(a, b) < 0.3f;
            return stays;
        }

        /// <summary>The edges split so far, each under its first end: where the points on it begin, and in how many steps it is drawn.</summary>
        private struct EdgeList
        {
            private readonly int* _first;
            private UnsafeList<int4> _edges; // the other end, the first point, the next edge of the same first end, the steps

            public EdgeList(int vertices)
            {
                _first = Room<int>(vertices);
                UnsafeUtility.MemClear(_first, vertices * (long)sizeof(int));
                _edges = new UnsafeList<int4>(vertices * 2 + 8, Allocator.Temp);
            }

            public bool Find(int a, int b, out int points, out int steps)
            {
                for (var e = _first[a]; e > 0; e = _edges.Ptr[e - 1].z)
                {
                    points = _edges.Ptr[e - 1].y;
                    steps = _edges.Ptr[e - 1].w;
                    if (_edges.Ptr[e - 1].x == b) return true;
                }

                points = steps = 0;
                return false;
            }

            public void Add(int a, int b, int points, int steps)
            {
                _edges.Add(new int4(b, points, _first[a], steps));
                _first[a] = _edges.Length;
            }
        }

        /// <summary>The points of a face's lattice that lie on its four sides.</summary>
        private void Sides(ref Making m, ref EdgeList edges, int4 c, int level, int3 chunk, int finest, bool blank, int* grid)
        {
            var stride = level + 1;
            Side(ref m, ref edges, c.x, c.y, EdgeLevel(c.x, c.y, m.Dug, m.Sides, chunk, finest), level, blank, grid, stride);
            Side(ref m, ref edges, c.w, c.z, EdgeLevel(c.w, c.z, m.Dug, m.Sides, chunk, finest), level, blank, grid + level, stride);
            Side(ref m, ref edges, c.x, c.w, EdgeLevel(c.x, c.w, m.Dug, m.Sides, chunk, finest), level, blank, grid, 1);
            Side(ref m, ref edges, c.y, c.z, EdgeLevel(c.y, c.z, m.Dug, m.Sides, chunk, finest), level, blank, grid + level * stride, 1);
        }

        /// <summary>
        /// The vertices at the steps of <paramref name="level"/> from a to b, the edge itself drawn in <paramref name="drawn"/> steps: a point it does not draw is the nearest one it does.
        /// (<paramref name="blank"/>: what they are is filled in later.)
        /// </summary>
        private static void Side(ref Making m, ref EdgeList edges, int a, int b, int drawn, int level, bool blank, int* to, int step)
        {
            var back = a > b;
            if (back) (a, b) = (b, a);
            var first = 0;
            if (drawn > 1 && !edges.Find(a, b, out first, out _))
            {
                first = m.Count;
                edges.Add(a, b, first, drawn);
                for (var i = 1; i < drawn; i++)
                {
                    var id = m.Add();
                    if (blank) continue;
                    var t = (float)i / drawn;
                    Mix(ref m, id, a, b, a, new float3(1f - t, t, 0f), Curve(m.Verts[a], m.Verts[b], t));
                }
            }

            for (var i = 0; i <= level; i++)
            {
                var k = ((back ? level - i : i) * drawn * 2 + level) / (level * 2);
                to[i * step] = k <= 0 ? a : k >= drawn ? b : first + k - 1;
            }
        }

        /// <summary>The points of a face's lattice that lie inside it: on the curve over the triangle of the mesher's they lie in.</summary>
        private static void Inside(ref Making m, int4 c, int face, int level, int* grid)
        {
            var across = (face & OtherCut) != 0;
            var one = across ? new int3(c.x, c.y, c.w) : c.xyz;
            var two = across ? c.yzw : c.xzw;
            Bent first = default, second = default;
            if (level > 2)
            {
                first = new Bent(m.Verts[one.x], m.Verts[one.y], m.Verts[one.z]);
                second = new Bent(m.Verts[two.x], m.Verts[two.y], m.Verts[two.z]);
            }

            for (var i = 1; i < level; i++)
            for (var j = 1; j < level; j++)
            {
                var id = m.Add();
                grid[i * (level + 1) + j] = id;
                if (!across)
                {
                    if (i == j) Mix(ref m, id, c.x, c.z, c.x, new float3(level - i, i, 0f) / level, Curve(m.Verts[c.x], m.Verts[c.z], (float)i / level));
                    else if (i > j) Mix(ref m, id, one, new float3(level - i, i - j, j) / level, first);
                    else Mix(ref m, id, two, new float3(level - j, i, j - i) / level, second);
                }
                else if (i + j == level) Mix(ref m, id, c.y, c.w, c.y, new float3(i, j, 0f) / level, Curve(m.Verts[c.y], m.Verts[c.w], (float)j / level));
                else if (i + j < level) Mix(ref m, id, one, new float3(level - i - j, i, j) / level, first);
                else Mix(ref m, id, two, new float3(level - j, i + j - level, level - i) / level, second);
            }
        }

        /// <summary>How far the curve between two vertices leaves their chord at t.</summary>
        private static float3 Curve(in TerrainVertex a, in TerrainVertex b, float t)
        {
            var d = b.Position - a.Position;
            var wa = math.dot(d, a.Normal) * a.Normal; // the first control point's way off the chord: −wa / 3
            var wb = math.dot(d, b.Normal) * b.Normal; // the second's: +wb / 3
            var s = 1f - t;
            return Held(-wa * (s * s * t) + wb * (s * t * t));
        }

        /// <summary>
        /// The curve and the relief together, never farther than <see cref="MostOff"/> from the coarse face: what is seen is
        /// what the robot stands on and the clods lie on. Drawn in smoothly — cut off at 3 cm, lumps would have flat tops.
        /// </summary>
        private static float3 Near(float3 off) => off * (MostOff / math.sqrt(MostOff * MostOff + math.lengthsq(off)));

        private static float3 Held(float3 v)
        {
            var l = math.length(v);
            return l > MostBow ? v * (MostBow / l) : v;
        }

        /// <summary>The curve over a triangle (PN): how far the control points on its six half edges, and the middle one (3/2 of their mean, the plane as the base), lie off its plane.</summary>
        private readonly struct Bent
        {
            private readonly float3 _ab, _ba, _bc, _cb, _ca, _ac, _mid;

            public Bent(in TerrainVertex a, in TerrainVertex b, in TerrainVertex c)
            {
                (_ab, _ba, _bc) = (Off(a, b), Off(b, a), Off(b, c));
                (_cb, _ca, _ac) = (Off(c, b), Off(c, a), Off(a, c));
                _mid = (_ab + _ba + _bc + _cb + _ca + _ac) / 6f * 1.5f;
            }

            private static float3 Off(in TerrainVertex p, in TerrainVertex q) => -math.dot(q.Position - p.Position, p.Normal) * p.Normal / 3f;

            public float3 At(float3 w)
            {
                float s = w.x, t = w.y, r = w.z;
                return Held(3f * (s * s * t * _ab + s * t * t * _ba + t * t * r * _bc + t * r * r * _cb + r * r * s * _ca + s * s * r * _ac) + 6f * s * t * r * _mid);
            }
        }

        private static void Mix(ref Making m, int id, int3 of, float3 w, in Bent bent) => Mix(ref m, id, of.x, of.y, of.z, w, bent.At(w));

        private static void Mix(ref Making m, int id, int i0, int i1, int i2, float3 w, float3 off)
        {
            TerrainVertex a = m.Verts[i0], b = m.Verts[i1], c = m.Verts[i2];
            m.Bows[id] = off;
            m.Verts[id] = new TerrainVertex
            {
                Position = a.Position * w.x + b.Position * w.y + c.Position * w.z + off,
                Normal = math.normalizesafe(a.Normal * w.x + b.Normal * w.y + c.Normal * w.z, a.Normal),
                Color = Mix(a.Color, b.Color, c.Color, w),
                WeightsA = a.WeightsA * w.x + b.WeightsA * w.y + c.WeightsA * w.z,
                WeightsB = a.WeightsB * w.x + b.WeightsB * w.y + c.WeightsB * w.z,
            };
        }

        private static Color32 Mix(Color32 a, Color32 b, Color32 c, float3 w)
        {
            var v = (uint4)(int4)(Bytes(a) * w.x + Bytes(b) * w.y + Bytes(c) * w.z + 0.5f);
            var bytes = v.x | v.y << 8 | v.z << 16 | v.w << 24;
            return *(Color32*)&bytes;
        }

        private static float4 Bytes(Color32 c)
        {
            var v = *(uint*)&c;
            return (int4)(new uint4(v, v >> 8, v >> 16, v >> 24) & 255u);
        }

        /// <summary>
        /// Gives every vertex what it looks like: those that go on from an old one all that had, the others the relief of their ground. (Points on an edge are worked out from its two ends in the grid's space,
        /// the relief from where they are.)
        /// </summary>
        private void Dress(ref Making m, bool anyDug)
        {
            for (var i = 0; i < m.Count; i++)
            {
                if (m.Of[i] >= 0)
                {
                    var id = m.Of[i] & 0xFFFFFF;
                    var old = m.Own->Verts[id];
                    old.Position += m.Origin;
                    m.Verts[i] = old;
                    m.Eases[i] = m.Own->Eases[id];
                    if (m.Eases[i].From.w > TerrainEase.LongAgo) m.Eases[i].From.xyz += m.Origin;
                    else m.Eases[i] = Still(old);
                    continue;
                }

                var v = m.Verts[i];
                var o = TerrainEase.PackNormal(v.Normal);
                v.Color.g = (byte)math.round(o.x * 255f);
                v.Color.b = (byte)math.round(o.y * 255f);
                if (anyDug)
                {
                    var off = m.Bows[i];
                    if (Relief > 0f) off += Rough(ref v);
                    v.Position += Near(off) - m.Bows[i];
                }

                m.Verts[i] = v;
                m.Eases[i] = Still(v);
            }

            for (var i = 0; i < m.Middles.Length; i++)
            {
                var k = m.Middles.Ptr[i];
                TerrainVertex a = m.Verts[k.y], b = m.Verts[k.z];
                m.Verts[k.x] = new TerrainVertex
                {
                    Position = (a.Position + b.Position) * 0.5f,
                    Normal = math.normalizesafe(a.Normal + b.Normal, a.Normal),
                    Color = Mix(a.Color, b.Color, a.Color, new float3(0.5f, 0.5f, 0f)),
                    WeightsA = (a.WeightsA + b.WeightsA) * 0.5f,
                    WeightsB = (a.WeightsB + b.WeightsB) * 0.5f,
                };
                m.Eases[k.x] = Still(m.Verts[k.x]);
            }
        }

        // ---------------------------------------------------------------- the relief

        private float Column(int x, int z) => Intact[math.clamp(z, 0, SizeZ - 1) * SizeX + math.clamp(x, 0, SizeX - 1)];

        private float Top(int x, int z) => Surface[math.clamp(z, 0, SizeZ - 1) * SizeX + math.clamp(x, 0, SizeX - 1)];

        /// <summary>
        /// Whether a cell's ground was dug, and is split: a column round it was touched, or all of it lies under the surface (the untouched one goes through the cells
        /// it is drawn in). By the cell alone, not by where in it the vertex lies: at a pit's rim that moves with every bite, and faces split at one and not at the next
        /// leapt by the curve they lost.
        /// </summary>
        private bool IsDug(int3 c)
        {
            if (Column(c.x, c.z) + Column(c.x + 1, c.z) + Column(c.x, c.z + 1) + Column(c.x + 1, c.z + 1) < 4f) return true;
            return math.min(math.min(Top(c.x, c.z), Top(c.x + 1, c.z)), math.min(Top(c.x, c.z + 1), Top(c.x + 1, c.z + 1))) - (c.y + 1) > 0.1f / VoxelSize;
        }

        /// <summary>How much the ground at a point (grid space, metres) was dug: 0 the untouched surface … 1.</summary>
        private float DugAt(float3 p)
        {
            var g = p / VoxelSize;
            var c = (int2)math.floor(g.xz);
            var f = g.xz - c;
            var deep = math.smoothstep(0.6f, 1.1f, Top((int)math.round(g.x), (int)math.round(g.z)) * VoxelSize - p.y);
            if (deep >= 1f) return 1f; // (well under it: whatever the columns say)
            var k = math.lerp(math.lerp(Column(c.x, c.y), Column(c.x + 1, c.y), f.x), math.lerp(Column(c.x, c.y + 1), Column(c.x + 1, c.y + 1), f.x), f.y);
            return math.max(1f - math.smoothstep(0.3f, 0.9f, k), deep);
        }

        /// <summary>Leans a vertex's light with the relief, and says how far the relief stands off there.</summary>
        private float3 Rough(ref TerrainVertex v)
        {
            var p = v.Position;
            var dug = DugAt(p) * Relief;
            if (dug <= 0.001f) return float3.zero;
            var loose = v.Color.a / 255f;
            var r = Relieved(p, v, loose);
            var h = r.w;
            var grad = r.xyz;
            grad -= v.Normal * math.dot(grad, v.Normal);
            var off = v.Normal * math.clamp(h * dug, -MostRelief, MostRelief);
            v.Normal = math.normalizesafe(v.Normal - grad * dug, v.Normal);
            return off;
        }

        /// <summary>The slope (xyz) and the height (w) of the relief at a point, of the grounds it is made of.</summary>
        private float4 Relieved(float3 p, in TerrainVertex v, float loose)
        {
            var sum = float4.zero;
            var at = new ReliefTable.Place(p);
            var points = (uint*)ReliefPoints.GetUnsafeReadOnlyPtr();
            var blocks = (int*)BlockOf.GetUnsafeReadOnlyPtr();
            if (loose > 0.01f && blocks[8] >= 0) sum += loose * at.Sample(points, blocks[8]);
            if (loose >= 0.99f) return sum;
            float4* w = stackalloc float4[2];
            w[0] = v.WeightsA * (1f - loose);
            w[1] = v.WeightsB * (1f - loose);
            for (var of = math.bitmask(w[0] > 0.01f) | math.bitmask(w[1] > 0.01f) << 4; of != 0; of &= of - 1) // (one or two of the eight, mostly)
            {
                var i = math.tzcnt(of);
                if (blocks[i] >= 0) sum += ((float*)w)[i] * at.Sample(points, blocks[i]);
            }

            return sum;
        }
    }
}
