using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Mathematics;
using UnityEngine;

namespace Loam
{
    /// <summary>
    /// How what was drawn until now becomes what is drawn from now on, so that nothing of a change is seen in the frame it is drawn in.
    ///
    /// While the ground changes two skins of it are drawn, each of them whole: the old one on its way out of sight, the new one on its way to its place. Where a
    /// face was drawn before and still is, both have the very same one, and it is drawn once: it sets out from where each of its points is. The rest of the old
    /// skin — faces that are no more — stays where it is and sinks under the new ground; the rest of the new one starts out of sight under the old. What is seen
    /// is whichever lies in front, and as neither ever leaps, nothing does. (A face is known again by its edge of the grid: <see cref="Was"/>.)
    ///
    /// Where two chunks meet both work a point out from the same numbers, so the new skin stays shut on its way. The old one need not: behind it is always the new.
    /// </summary>
    public unsafe partial struct TerrainRefineJob
    {
        /// <summary>How far (m) under the old skin a point of the new one starts that would stand out of it.</summary>
        private const float Skin = 0.004f;
        /// <summary>How deep (m) under the new ground's faces the old skin ends: the drawn ground lies up to <see cref="MostOff"/> under those.</summary>
        private const float Deep = MostOff + 0.02f;
        /// <summary>So long (s) after it set out a face that is no more lies under the ground: it need not be drawn from then on (<see cref="Whole"/>).</summary>
        public const float GoneSeconds = TerrainEase.GoneSeconds;
        /// <summary>After so many seconds a face that is in fours for a while only (<see cref="Turning"/>) has come to lie, and to be lit, as its two triangles do.</summary>
        public const float TurnedSeconds = TerrainEase.LookSeconds * 4f;
        /// <summary>How many cells along its axis the face is looked for that took another's place.</summary>
        private const int Reach = 8;
        /// <summary>The last number behind the indices of a mesh this job wrote.</summary>
        private const int Signed = 0x4C6F616E;

        // ---------------------------------------------------------------- what is behind the indices that are drawn
        // The faces (which, and where its triangles begin; one more says where the last ends), sorted; the faces that are no more, likewise (and where they are going:
        // Way); which of the chunk's samples were ground, a bit each; the corners the mesher gave (MarkOf) and what all of it was drawn by (Header); how many of both kinds of
        // faces and of corners; Signed.

        private enum Known : byte { Unasked, Nothing, Empty, Shown }

        /// <summary>What a chunk is drawn with until now.</summary>
        private struct Was
        {
            public TerrainVertex* Verts;
            public TerrainEaseVertex* Eases;
            public int* Index;
            public int2* Faces, Bare;
            public int4* Gone;
            public uint* Ground;
            public uint4 Header;
            /// <summary>How many vertices it has, indices that draw, faces, faces that are no more, and corners of the mesher's.</summary>
            public int Count, Drawn, FaceCount, GoneCount, BareCount;
            public int3 First;
            public float3 Origin;
            public Known State;
            /// <summary>(<see cref="Known.Empty"/>: no surface in it) it was ground through and through.</summary>
            public bool AllGround;
            /// <summary>Per row of its cells: where its faces begin among <see cref="Faces"/>, and where the last ones end (null: none was looked for yet).</summary>
            public int* Rows;
            /// <summary>Its vertices as they are drawn now, those that were asked for (<see cref="Told"/>).</summary>
            public Point* Points;
            public bool* Told;
        }

        /// <summary>A face that was drawn until now.</summary>
        private struct Old
        {
            public Was* Of;
            public int2 Face;
            public int Level;

            public int At(int i, int j) => Lattice(Of->Index, Face, Level, i, j);
            /// <summary>Its corner in the cell that lies <paramref name="k"/> &amp; 1 back along the first axis across it, and k &gt;&gt; 1 along the second.</summary>
            public int Corner(int k) => At((k & 1) == 0 ? Level : 0, k >> 1 == 0 ? Level : 0);
        }

        /// <summary>What is being drawn.</summary>
        private struct Making
        {
            /// <summary>The vertices; what each sets out from; and how far it lies off its coarse face.</summary>
            public TerrainVertex* Verts;
            public TerrainEaseVertex* Eases;
            public float3* Bows;
            /// <summary>Per vertex: <see cref="Unset"/>, or it is settled where it sets out from (<see cref="Last"/>), or that and the next copy of it that sets out from elsewhere.</summary>
            public int* Next;
            /// <summary>Per vertex: the old one it goes on from (<see cref="Key"/>), or -1.</summary>
            public int* Of;
            public int Count;
            private int _room;
            public UnsafeList<int> Tris;
            public UnsafeList<int2> Faces;
            public UnsafeList<int4> Gone;
            /// <summary>Per face: which it was among those drawn until now, -1 — it was not there —, or <see cref="Settled"/>.</summary>
            public UnsafeList<int> Old;
            /// <summary>The faces drawn until now that are no more.</summary>
            public UnsafeList<int> Went;
            /// <summary>Of each face that is in fours for a while only: the vertex in its middle, and the two of its corners it lies half way between, as they are drawn. At rest it looks as its two triangles do.</summary>
            public UnsafeList<int3> Middles;
            /// <summary>The cells in and next to the chunk that the mesher wrote something of, in its order, and what (<see cref="VoxelGrid.NativeVertex"/>).</summary>
            public UnsafeList<int4> Cells;
            /// <summary>Per cell from the one before the chunk's first to one after its last, where there is a vertex: which of <see cref="Cells"/> it is. Per one of those: its vertex here, or -1.</summary>
            public int* Slots, VertexOf;
            /// <summary>Per one of <see cref="Cells"/> and axis: the normal (as long as it is large) of the face drawn across the edge from its first sample; 0 if there is none.</summary>
            public float3* Lit;
            /// <summary>Per vertex of the mesher's: where it is and how it is lit before its relief.</summary>
            public float3* BareAt, BareLit;
            public EdgeList Edges;
            /// <summary>Per vertex of the mesher's: whether its cell was dug, which sides of the chunk it lies on, whether it is still the one that was drawn, and what the next redraw knows it by.</summary>
            public byte* Dug, Sides, Same;
            public int2* Bare;
            public int BareCount;
            public uint4 Header;
            /// <summary>Per vertex of the mesh as it is: what faces dug free are drawn with there, + 1; 0 not known yet.</summary>
            public int* Told;
            /// <summary>Per vertex that is a corner of ground that rose: how many cells it comes up, + 1 (0 not known yet, -1 out of nowhere), and the old one it comes out of (<see cref="Key"/>).</summary>
            public int2* Foot;
            /// <summary>Vertices as they are drawn now, on the way they have set out on, those that were asked for (<see cref="Seen"/>): of the first so many.</summary>
            public Point* Points;
            public bool* Seen;
            public int Whole;
            /// <summary>Faces dug free looked at already (<see cref="OpenedBy"/>).</summary>
            public Opened* Opened;
            public bool* Looked;
            /// <summary>How corners of the old skin and its sides fall, those asked for already (<see cref="FallOf"/>): the cell, and which way and how far.</summary>
            public int4* Falls;
            /// <summary>Corners of the new skin looked up already (<see cref="CornerOf"/>), and for which way each (0: none).</summary>
            public Corner* Corners;
            public byte* Ways;
            /// <summary>Rows of samples round the chunk, a bit each: which are ground, which were; which rows have been read (1, 2); and where the first sample lies.</summary>
            public ulong* Now, Then;
            public byte* Read;
            public int3 Low;
            public int Deep;
            /// <summary>How much of the way is left to what set out then (<see cref="TerrainEase.Left"/>, <see cref="TerrainEase.LookLeft"/>): most set out together.</summary>
            public float Since, Left, LookLeft;
            public Was* Around, Own;
            public int3 First;
            public float3 Origin;
            public int Index;

            public void Begin(int vertices, int indices, int coarse)
            {
                Since = float.NaN;
                BareCount = coarse;
                Grow(vertices);
                Tris = new UnsafeList<int>(indices, Allocator.Temp);
                Faces = new UnsafeList<int2>(coarse * 2 + 16, Allocator.Temp);
                Old = new UnsafeList<int>(coarse * 2 + 16, Allocator.Temp);
                Cells = new UnsafeList<int4>(coarse * 2 + 16, Allocator.Temp);
                Went = new UnsafeList<int>(64, Allocator.Temp);
                Gone = new UnsafeList<int4>(64, Allocator.Temp);
                Middles = new UnsafeList<int3>(16, Allocator.Temp);
                Dug = Room<byte>(coarse);
                Sides = Room<byte>(coarse);
                Same = Room<byte>(coarse);
                Bare = Room<int2>(coarse);
                BareAt = Room<float3>(coarse);
                BareLit = Room<float3>(coarse);
            }

            /// <summary>One more vertex: it is to be filled in.</summary>
            public int Add()
            {
                if (Count == _room) Grow(_room * 2);
                Blank(Count);
                return Count++;
            }

            public void Blank(int id)
            {
                Next[id] = Unset;
                Of[id] = -1;
                Bows[id] = default;
            }

            private void Grow(int room)
            {
                _room = room;
                Verts = Moved(Verts, Count, room);
                Eases = Moved(Eases, Count, room);
                Bows = Moved(Bows, Count, room);
                Next = Moved(Next, Count, room);
                Of = Moved(Of, Count, room);
            }

            private static T* Moved<T>(T* from, int count, int room) where T : unmanaged
            {
                var to = Room<T>(room);
                if (count > 0) UnsafeUtility.MemCpy(to, from, count * (long)sizeof(T));
                return to;
            }
        }

        private static T* Cleared<T>(int length) where T : unmanaged
        {
            var room = Room<T>(length);
            UnsafeUtility.MemClear(room, length * (long)sizeof(T));
            return room;
        }

        /// <summary>The ground at a point as it is drawn at one moment: where, and with what look (of its light and its shape's normal the direction counts: they are mixed of others').</summary>
        private struct Point
        {
            private float4 _at, _light, _shape; // (four lanes each, as the processor has them: in the spare ones how loose and how bound it is)
            public float4 A, B;

            public float3 At { readonly get => _at.xyz; set => _at.xyz = value; }
            public float3 Light { readonly get => _light.xyz; set => _light.xyz = value; }
            public float3 Shape { readonly get => _shape.xyz; set => _shape.xyz = value; }
            /// <summary>How loose, how bound.</summary>
            public float2 Loose
            {
                readonly get => new float2(_at.w, _light.w);
                set
                {
                    _at.w = value.x;
                    _light.w = value.y;
                }
            }

            public static Point operator *(in Point p, float w) => new Point { _at = p._at * w, _light = p._light * w, _shape = p._shape * w, A = p.A * w, B = p.B * w };
            public static Point operator +(in Point p, in Point q) => new Point { _at = p._at + q._at, _light = p._light + q._light, _shape = p._shape + q._shape, A = p.A + q.A, B = p.B + q.B };

            /// <summary>Between this (0) and another (1): its place at one share of the way, its look at another.</summary>
            public readonly Point Toward(in Point p, float place, float look) => new Point
            {
                _at = math.lerp(_at, p._at, new float4(place, place, place, look)), _light = math.lerp(_light, p._light, look), _shape = math.lerp(_shape, p._shape, look),
                A = math.lerp(A, p.A, look), B = math.lerp(B, p.B, look),
            };
        }

        private static Point Arrived(in TerrainVertex v) => new Point
        {
            At = v.Position, Light = math.normalizesafe(v.Normal), Shape = TerrainEase.UnpackNormal(new float2(v.Color.g, v.Color.b) / 255f), Loose = new float2(v.Color.a, v.Color.r) / 255f,
            A = v.WeightsA, B = v.WeightsB,
        };

        /// <summary>
        /// A vertex as it is drawn now, in the grid's space: the shader's own sums, made where it makes them. (Both ends of its way are put there first. The next chunk has a copy of what lies on the seam: made in
        /// each chunk's own space, the two came out a rounding apart, set out from there, and now and then a point of the void was seen between them.)
        /// </summary>
        /// <param name="origin">Where the vertex's space begins in the grid's.</param>
        private Point Drawing(ref Making m, in TerrainVertex v, in TerrainEaseVertex e, float3 origin = default)
        {
            var to = Arrived(v);
            to.At += origin;
            if (e.From.w <= TerrainEase.LongAgo) return to;
            float left = LeftSince(ref m, e.From.w), look = m.LookLeft;
            return to.Toward(new Point
            {
                At = e.From.xyz + origin, Light = TerrainEase.UnpackNormal(e.Look.Look.zw), Shape = TerrainEase.ShapeOf(e.Look.Look), Loose = TerrainEase.LooseOf(e.Look.Look), A = e.Look.WeightsA, B = e.Look.WeightsB,
            }, left, look);
        }

        /// <summary>How much of the way is left to what set out then (and of the change of its look: <see cref="Making.LookLeft"/>).</summary>
        private float LeftSince(ref Making m, float when)
        {
            if (when != m.Since) (m.Since, m.Left, m.LookLeft) = (when, TerrainEase.Left(Now - when), TerrainEase.LookLeft(Now - when));
            return m.Left;
        }

        /// <summary>An old vertex as it is drawn now, in the grid's space (worked out once: every face round it asks).</summary>
        private Point* Drawing(ref Making m, Was* was, int id)
        {
            if (was->Told == null)
            {
                was->Points = Room<Point>(was->Count);
                was->Told = Cleared<bool>(was->Count);
            }

            var p = was->Points + id;
            if (was->Told[id]) return p;
            was->Told[id] = true;
            *p = Drawing(ref m, was->Verts[id], was->Eases[id], was->Origin);
            return p;
        }

        /// <summary>… and once it has arrived.</summary>
        private static Point Arrived(Was* was, int id)
        {
            var p = Arrived(was->Verts[id]);
            p.At += was->Origin;
            return p;
        }

        private Was* Near(ref Making m, int3 off)
        {
            var at = TerrainEaseHistory.AroundIndex(off.x, off.y, off.z);
            var w = m.Around + at;
            if (w->State != Known.Unasked) return w;
            w->State = Known.Nothing;
            var k = DrawnAround.Length > m.Index * TerrainEaseHistory.Around + at ? DrawnAround[m.Index * TerrainEaseHistory.Around + at] : -1;
            if (k < 0) return w;
            var md = Drawn[k];
            w->First = m.First + off * ChunkSize;
            w->Origin = (float3)w->First * VoxelSize;
            if (md.vertexCount == 0)
            {
                // (No surface went through it: it was all ground or all air, and most of it still is.)
                w->State = Known.Empty;
                var ground = 0;
                for (var c = 0; c < 8; c++) ground += Solid(w->First + new int3(c & 1, (c >> 1) & 1, c >> 2) * (ChunkSize - 1)) ? 1 : -1;
                w->AllGround = ground + (Solid(w->First + ChunkSize / 2) ? 1 : -1) > 0;
                return w;
            }

            var index = md.GetIndexData<int>();
            var n = index.Length;
            var ints = (int*)index.GetUnsafeReadOnlyPtr();
            if (n < 4 || ints[n - 1] != Signed || md.vertexBufferCount < 2) return w;
            w->State = Known.Shown;
            w->Index = ints;
            w->Verts = (TerrainVertex*)md.GetVertexData<TerrainVertex>().GetUnsafeReadOnlyPtr();
            w->Eases = (TerrainEaseVertex*)md.GetVertexData<TerrainEaseVertex>(1).GetUnsafeReadOnlyPtr();
            w->Count = md.vertexCount;
            w->FaceCount = ints[n - 4];
            w->GoneCount = ints[n - 3];
            w->BareCount = ints[n - 2];
            var at0 = n - 8;
            w->Header = *(uint4*)(ints + at0);
            at0 -= w->BareCount * 2;
            w->Bare = (int2*)(ints + at0);
            at0 -= GroundWords;
            w->Ground = (uint*)(ints + at0);
            at0 -= (w->GoneCount + 1) * 4;
            w->Gone = (int4*)(ints + at0);
            at0 -= (w->FaceCount + 1) * 2;
            w->Faces = (int2*)(ints + at0);
            w->Drawn = at0;
            return w;
        }

        /// <summary>Writes down, behind the indices that are drawn, what the next redraw knows this ground by.</summary>
        private void Keep(ref Making m)
        {
            int faces = m.Faces.Length * 2, gone = m.Gone.Length * 4, first = m.Tris.Length, bare = m.BareCount * 2;
            m.Tris.Resize(first + faces + gone + GroundWords + bare + 8);
            var to = m.Tris.Ptr + first;
            UnsafeUtility.MemCpy(to, m.Faces.Ptr, faces * (long)sizeof(int));
            to += faces;
            UnsafeUtility.MemCpy(to, m.Gone.Ptr, gone * (long)sizeof(int));
            to += gone;
            KeepGround(m.First, (uint*)to);
            to += GroundWords;
            UnsafeUtility.MemCpy(to, m.Bare, bare * (long)sizeof(int));
            to += bare;
            *(uint4*)to = m.Header;
            to[4] = m.Faces.Length - 1;
            to[5] = m.Gone.Length - 1;
            to[6] = m.BareCount;
            to[7] = Signed;
        }

        private int GroundWords => WordsOf(ChunkSize);

        private static int WordsOf(int chunkSize) => (chunkSize * chunkSize * chunkSize + 31) / 32;

        /// <summary>(For the tests.) The faces this job drew the ground that is with, from all the indices of a mesh of its: which each is, and where its triangles begin; one more says where the last end.</summary>
        internal static NativeArray<int2> FacesOf(NativeArray<int> indices, int chunkSize)
        {
            var n = indices.Length;
            if (n < 8 || indices[n - 1] != Signed) return default;
            int faces = (indices[n - 4] + 1) * 2, behind = (indices[n - 3] + 1) * 4 + WordsOf(chunkSize) + indices[n - 2] * 2 + 8;
            return indices.GetSubArray(n - behind - faces, faces).Reinterpret<int2>(sizeof(int));
        }

        /// <summary>Writes down which of the chunk's samples are ground, a bit each.</summary>
        private void KeepGround(int3 first, uint* to)
        {
            UnsafeUtility.MemClear(to, GroundWords * (long)sizeof(uint));
            var samples = (byte*)Density.GetUnsafeReadOnlyPtr();
            int wide = math.min(ChunkSize, SizeX - first.x), n = 0;
            for (var y = first.y; y < first.y + ChunkSize; y++)
            for (var z = first.z; z < first.z + ChunkSize; z++, n += ChunkSize)
            {
                if (y >= SizeY || z >= SizeZ) continue;
                var row = samples + (y * SizeZ + z) * SizeX + first.x;
                var x = 0;
                if ((ChunkSize & 7) == 0) // (then eight at a time lie in one word)
                    for (; x + 8 <= wide; x += 8) to[(n + x) >> 5] |= (uint)SurfaceRelax.Eight(row + x) << ((n + x) & 31);
                for (; x < wide; x++) to[(n + x) >> 5] |= (uint)(row[x] >> 7) << ((n + x) & 31);
            }
        }

        /// <summary>Whether a sample is ground (as the mesher reads it: ground under the grid, air over it).</summary>
        private bool Solid(int3 s) =>
            s.y < 0 || (s.y < SizeY && Density[Idx(new int3(math.clamp(s.x, 0, SizeX - 1), s.y, math.clamp(s.z, 0, SizeZ - 1)))] >= VoxelGrid.Iso);

        private bool Solid(ref Making m, int3 s)
        {
            var at = s - m.Low;
            return IsNear(m, at, 0) ? ((NowAt(ref m, at.y, at.z) >> at.x) & 1) != 0 : Solid(s);
        }

        /// <summary>Whether a sample was ground when its chunk was drawn last.</summary>
        private bool WasSolid(ref Making m, int3 s)
        {
            var at = s - m.Low;
            if (IsNear(m, at, 0)) return ((ThenAt(ref m, at.y, at.z) >> at.x) & 1) != 0;
            if (s.y < 0 || s.y >= SizeY) return s.y < 0;
            s = new int3(math.clamp(s.x, 0, SizeX - 1), s.y, math.clamp(s.z, 0, SizeZ - 1));
            var off = s / ChunkSize - m.First / ChunkSize;
            if (math.any(math.abs(off) > 1)) return Solid(s);
            var w = Near(ref m, off);
            if (w->State != Known.Shown) return w->State == Known.Empty ? w->AllGround : Solid(s);
            var l = s - w->First;
            return Bits(w->Ground, (l.y * ChunkSize + l.z) * ChunkSize + l.x, 1) != 0;
        }

        // Most of what is asked is asked of the samples round a few faces: those within Beside of the chunk are read a row at a time, a bit each, once.

        /// <summary>How many samples beside the chunk are kept so, each way (a face falls no farther than <see cref="MostFall"/>).</summary>
        private const int Beside = 20;

        private void BeginRows(ref Making m)
        {
            m.Deep = ChunkSize + Beside * 2;
            m.Low = m.First - new int3(math.max(64 - ChunkSize, 0) / 2, Beside, Beside);
            m.Now = Room<ulong>(m.Deep * m.Deep);
            m.Then = Room<ulong>(m.Deep * m.Deep);
            m.Read = Cleared<byte>(m.Deep * m.Deep);
        }

        /// <summary>Whether a sample — and the next <paramref name="more"/> each way — are among those rows.</summary>
        private static bool IsNear(in Making m, int3 at, int more) =>
            (uint)at.x < (uint)(64 - more) && (uint)at.y < (uint)(m.Deep - more) && (uint)at.z < (uint)(m.Deep - more);

        private ulong NowAt(ref Making m, int y, int z)
        {
            var r = y * m.Deep + z;
            if ((m.Read[r] & 1) != 0) return m.Now[r];
            m.Read[r] |= 1;
            int at = m.Low.y + y, lo = math.max(-m.Low.x, 0), hi = math.min(SizeX - m.Low.x, 64);
            var bits = at < 0 ? ulong.MaxValue : 0ul;
            if (at >= 0 && at < SizeY)
            {
                var row = (byte*)Density.GetUnsafeReadOnlyPtr() + (at * SizeZ + math.clamp(m.Low.z + z, 0, SizeZ - 1)) * SizeX + m.Low.x;
                var x = lo;
                for (; x + 8 <= hi; x += 8) bits |= SurfaceRelax.Eight(row + x) << x;
                for (; x < hi; x++) bits |= (ulong)(row[x] >> 7) << x;
                bits = Widened(bits, lo, hi);
            }

            return m.Now[r] = bits;
        }

        private ulong ThenAt(ref Making m, int y, int z)
        {
            var r = y * m.Deep + z;
            if ((m.Read[r] & 2) != 0) return m.Then[r];
            m.Read[r] |= 2;
            var bits = NowAt(ref m, y, z);
            var s = new int3(0, m.Low.y + y, math.clamp(m.Low.z + z, 0, SizeZ - 1));
            var off = s / ChunkSize - m.First / ChunkSize;
            if (s.y >= 0 && s.y < SizeY && math.all(math.abs(off.yz) <= 1))
            {
                for (off.x = -1; off.x <= 1; off.x++)
                {
                    int first = m.First.x + off.x * ChunkSize, lo = first - m.Low.x, hi = math.min(math.min(lo + ChunkSize, SizeX - m.Low.x), 64);
                    if (first < 0 || first >= SizeX) continue;
                    var w = Near(ref m, off);
                    if (w->State == Known.Nothing) continue; // (as it is now)
                    var l = s - w->First;
                    var part = w->State == Known.Empty ? w->AllGround ? ulong.MaxValue : 0ul : Bits(w->Ground, (l.y * ChunkSize + l.z) * ChunkSize, math.min(ChunkSize, 64));
                    var mask = UpTo(hi) & ~UpTo(math.max(lo, 0));
                    bits = (bits & ~mask) | ((lo < 0 ? part >> -lo : part << lo) & mask);
                }

                bits = Widened(bits, math.max(-m.Low.x, 0), math.min(SizeX - m.Low.x, 64));
            }

            return m.Then[r] = bits;
        }

        private static ulong UpTo(int n) => n >= 64 ? ulong.MaxValue : (1ul << n) - 1;

        /// <summary>A row of which only the bits from <paramref name="lo"/> to before <paramref name="hi"/> lie in the world: beyond it is as at its rim.</summary>
        private static ulong Widened(ulong bits, int lo, int hi)
        {
            if (lo > 0) bits = (bits & ~UpTo(lo)) | (((bits >> lo) & 1) != 0 ? UpTo(lo) : 0);
            if (hi < 64) bits = (bits & UpTo(hi)) | (((bits >> (hi - 1)) & 1) != 0 ? ~UpTo(hi) : 0);
            return bits;
        }

        private static ulong Bits(uint* words, int at, int count)
        {
            var bits = 0ul;
            for (var k = 0; k < count;)
            {
                int i = at + k, take = math.min(32 - (i & 31), count - k);
                bits |= ((words[i >> 5] >> (i & 31)) & UpTo(take)) << k;
                k += take;
            }

            return bits;
        }

        /// <summary>Which of a cell's eight samples are ground (bit x + 2y + 4z) …</summary>
        private int Samples(ref Making m, int3 c)
        {
            var at = c - m.Low;
            if (IsNear(m, at, 1)) return Pairs(NowAt(ref m, at.y, at.z) >> at.x, NowAt(ref m, at.y + 1, at.z) >> at.x, NowAt(ref m, at.y, at.z + 1) >> at.x, NowAt(ref m, at.y + 1, at.z + 1) >> at.x);
            var bits = 0;
            for (var k = 0; k < 8; k++)
                if (Solid(c + Offset(k))) bits |= 1 << k;
            return bits;
        }

        /// <summary>… and which were.</summary>
        private int SamplesWere(ref Making m, int3 c)
        {
            var at = c - m.Low;
            if (IsNear(m, at, 1)) return Pairs(ThenAt(ref m, at.y, at.z) >> at.x, ThenAt(ref m, at.y + 1, at.z) >> at.x, ThenAt(ref m, at.y, at.z + 1) >> at.x, ThenAt(ref m, at.y + 1, at.z + 1) >> at.x);
            var bits = 0;
            for (var k = 0; k < 8; k++)
                if (WasSolid(ref m, c + Offset(k))) bits |= 1 << k;
            return bits;
        }

        private static int Pairs(ulong a, ulong b, ulong c, ulong d) => (int)((a & 3) | (b & 3) << 2 | (c & 3) << 4 | (d & 3) << 6);

        private static int3 Offset(int sample) => new int3(sample & 1, (sample >> 1) & 1, sample >> 2);

        /// <summary>The sample of a cell at the low end of the edge along <paramref name="axis"/> that lies <paramref name="k"/> &amp; 1 on along the first axis across it, and k &gt;&gt; 1 along the second.</summary>
        private static int EndOf(int axis, int k) => ((k & 1) << ((axis + 1) % 3)) | ((k >> 1) << ((axis + 2) % 3));

        /// <summary>Whether both skins have a corner in a cell: it is the very same one, on its way from where it was to where it is, so neither comes open there.</summary>
        private static bool IsJoint(int was, int now) => was != 0 && was != 255 && now != 0 && now != 255;

        /// <summary>The face drawn round the edge from sample p along an axis, its ground at p (<paramref name="low"/>) or at the edge's other end.</summary>
        private bool FaceAt(int3 p, int axis, out bool low)
        {
            low = false;
            if (math.any(p < 0) || p.x >= SizeX || p.y >= SizeY || p.z >= SizeZ) return false;
            var v = Vertex[Idx(p)];
            low = (v & VoxelGrid.CornerSolid) != 0;
            return (v & (VoxelGrid.EdgeX << axis)) != 0;
        }

        /// <summary>The same face among those drawn until now.</summary>
        private bool Find(ref Making m, int3 p, int axis, bool low, out Old old)
        {
            old = default;
            if (math.any(p < 0) || p.x >= SizeX || p.y >= SizeY || p.z >= SizeZ) return false;
            var off = p / ChunkSize - m.First / ChunkSize;
            if (math.any(math.abs(off) > 1)) return false;
            var w = Near(ref m, off);
            if (w->State != Known.Shown) return false;
            if (w->Rows == null) Sort(w);
            var l = p - w->First;
            int row = l.y * ChunkSize + l.z, key = (row * ChunkSize + l.x) * 3 + axis;
            for (var f = w->Rows[row]; f < w->Rows[row + 1]; f++)
            {
                if (w->Faces[f].x >> FaceShift != key) continue;
                if ((w->Faces[f].x & Low) != 0 != low) return false;
                old = new Old { Of = w, Face = w->Faces[f], Level = LevelOf(w->Faces, f) };
                return true;
            }

            return false;
        }

        private void Sort(Was* w)
        {
            int rows = ChunkSize * ChunkSize, row = 0;
            w->Rows = Room<int>(rows + 1);
            for (var f = 0; f < w->FaceCount; f++)
                for (var of = (w->Faces[f].x >> FaceShift) / (ChunkSize * 3); row <= of; row++) w->Rows[row] = f;
            for (; row <= rows; row++) w->Rows[row] = w->FaceCount;
        }

        /// <summary>The vertex a cell had: that of a face which stays, if there is one.</summary>
        private bool Had(ref Making m, int3 c, int was, int now, out Old old, out int id)
        {
            for (var pass = 0; pass < 2; pass++)
            for (var axis = 0; axis < 3; axis++)
            for (var k = 0; k < 4; k++)
            {
                int p = EndOf(axis, k), q = p | (1 << axis);
                bool low = ((was >> p) & 1) != 0, high = ((was >> q) & 1) != 0;
                if (low == high || (pass == 0 && (((now >> p) & 1) != 0 != low || ((now >> q) & 1) != 0 != high))) continue;
                if (!Find(ref m, c + Offset(p), axis, low, out old)) continue;
                id = old.Corner(k);
                return true;
            }

            old = default;
            id = -1;
            return false;
        }

        /// <summary>An old face with the side between a cell and the next one along <paramref name="e"/> (one that stays, if there is one), and which of its sides that is.</summary>
        private bool HadSide(ref Making m, int3 c, int e, out Old old, out int side)
        {
            int a = (e + 1) % 3, b = (e + 2) % 3, was = SamplesWere(ref m, c), now = Samples(ref m, c);
            for (var pass = 0; pass < 2; pass++)
            for (var k = 0; k < 4; k++)
            {
                int h = k >> 1, round = (k & 1) == 0 ? a : b;
                side = (k & 1) == 0 ? 3 - h : 1 - h;
                int p = (1 << e) | (h << ((k & 1) == 0 ? b : a)), q = p | (1 << round);
                var low = ((was >> p) & 1) != 0;
                if (((was >> q) & 1) != 0 == low || (pass == 0 && (((now >> p) & 1) != 0 != low || ((now >> q) & 1) != 0 == low))) continue;
                if (Find(ref m, c + Offset(p), round, low, out old)) return true;
            }

            old = default;
            side = 0;
            return false;
        }

        /// <summary>A face, and the old one whose place it took when it was dug free.</summary>
        private struct Opened
        {
            /// <summary>Its edge: the sample that starts at, and along which axis.</summary>
            public int4 Edge;
            public Old Was;
            /// <summary>How many cells off that is; 0: there is no such face, or none whose place it took.</summary>
            public int Far;
        }

        /// <summary>The old face whose place the one round this edge took (each is asked for by its four corners, its four sides and itself: looked for once).</summary>
        private Opened* OpenedBy(ref Making m, int3 p, int axis)
        {
            const int kept = 8 * 8 * 8 * 3;
            if (m.Opened == null)
            {
                m.Opened = Room<Opened>(kept);
                m.Looked = Cleared<bool>(kept);
            }

            var at = ((p.x & 7) | (p.y & 7) << 3 | (p.z & 7) << 6) * 3 + axis;
            var o = m.Opened + at;
            var edge = new int4(p, axis);
            if (m.Looked[at] && math.all(o->Edge == edge)) return o;
            m.Looked[at] = true;
            o->Edge = edge;
            o->Far = FaceAt(p, axis, out var low) && Before(ref m, ref p, axis, low, out var far) && Find(ref m, p, axis, low, out o->Was) ? far : 0;
            return o;
        }

        /// <summary>From a face dug free to the old one whose place it took, out of the ground along its axis. False if there is none within <see cref="Reach"/> (<paramref name="p"/> is then of no use).</summary>
        private bool Before(ref Making m, ref int3 p, int axis, bool low, out int far)
        {
            var step = int3.zero;
            step[axis] = 1;
            var into = low ? -step : step;
            var air = low ? p + step : p;
            for (far = 1; far <= Reach; far++)
            {
                air -= into;
                if (Solid(ref m, air)) break; // (the other side of what was hollowed out)
                if (WasSolid(ref m, air)) continue;
                p = low ? air + into : air;
                return true;
            }

            return false;
        }

        // ---------------------------------------------------------------- the points of a face

        private static int LevelOf(int2* faces, int at)
        {
            var n = (faces[at + 1].y - faces[at].y) / 6;
            return n == 1 ? 1 : n == 4 ? 2 : 4;
        }

        /// <summary>Where the point <paramref name="k"/> of a side stands among a lattice's points: side 0 from a to b, 1 from d to c, 2 from a to d, 3 from b to c.</summary>
        private static int OnSide(int side, int k, int level) => side < 2 ? k * (level + 1) + side * level : (side - 2) * level * (level + 1) + k;

        /// <summary>How fine a side is drawn: one shared with a coarser chunk at that one's level (<see cref="OnEdge"/>: some of its points fall together then).</summary>
        private static int SideLevel(int* ids, int side, int level)
        {
            if (level == 1) return 1;
            int p = ids[OnSide(side, 0, level)], mid = ids[OnSide(side, level / 2, level)], q = ids[OnSide(side, level, level)];
            if (mid == p || mid == q) return 1;
            if (level == 2) return 2;
            var one = ids[OnSide(side, 1, level)];
            return one == p || one == mid ? 2 : 4;
        }

        private static void Read(int* index, int2 face, int level, int* ids)
        {
            // (Each square's a and c: all of them but two.)
            var at = index + face.y;
            var stride = level + 1;
            for (var i = 0; i < level; i++)
            for (var j = 0; j < level; j++, at += 6)
            {
                ids[i * stride + j] = at[0];
                ids[(i + 1) * stride + j + 1] = at[3];
            }

            ids[level * stride] = Lattice(index, face, level, level, 0);
            ids[level] = Lattice(index, face, level, 0, level);
        }

        /// <summary>… only those of one of its sides.</summary>
        private static void ReadSide(int* index, int2 face, int level, int side, int* ids)
        {
            for (var k = 0; k <= level; k++) ids[OnSide(side, k, level)] = side < 2 ? Lattice(index, face, level, k, side * level) : Lattice(index, face, level, (side - 2) * level, k);
        }

        /// <summary>An old face's points as they are drawn now: which vertices they are, and what those look like.</summary>
        private void Read(ref Making m, in Old old, int* ids, Point** seen)
        {
            Read(old.Of->Index, old.Face, old.Level, ids);
            for (var i = 0; i < (old.Level + 1) * (old.Level + 1); i++) seen[i] = Drawing(ref m, old.Of, ids[i]);
        }

        /// <summary>An old face at (s, t) of its lattice (0 … its level along each axis across it) as it is drawn now.</summary>
        private static Point Sample(in Old old, Point** seen, float s, float t)
        {
            var n = old.Level;
            int i = math.clamp((int)math.floor(s), 0, n - 1), j = math.clamp((int)math.floor(t), 0, n - 1);
            s -= i;
            t -= j;
            var at = seen + i * (n + 1) + j;
            if (s < 1e-4f && t < 1e-4f) return **at;
            Point* a = at[0], b = at[n + 1], c = at[n + 2], d = at[1];
            if (CutAcross(old.Face.x, n, i, j))
                return s + t <= 1f ? *a * (1f - s - t) + *b * s + *d * t : *c * (s + t - 1f) + *b * (1f - t) + *d * (1f - s);
            return s >= t ? *a * (1f - s) + *b * (s - t) + *c * t : *a * (1f - t) + *c * s + *d * (t - s);
        }

        /// <summary>… and only where that is.</summary>
        private static float3 PlaceOf(in Old old, Point** seen, float s, float t)
        {
            var n = old.Level;
            int i = math.clamp((int)math.floor(s), 0, n - 1), j = math.clamp((int)math.floor(t), 0, n - 1);
            s -= i;
            t -= j;
            var at = seen + i * (n + 1) + j;
            if (s < 1e-4f && t < 1e-4f) return (*at)->At;
            float3 a = at[0]->At, b = at[n + 1]->At, c = at[n + 2]->At, d = at[1]->At;
            if (CutAcross(old.Face.x, n, i, j))
                return s + t <= 1f ? a * (1f - s - t) + b * s + d * t : c * (s + t - 1f) + b * (1f - t) + d * (1f - s);
            return s >= t ? a * (1f - s) + b * (s - t) + c * t : a * (1f - t) + c * s + d * (t - s);
        }

        /// <summary>A point at <paramref name="t"/> (0..1) along an old face's side as it is drawn now; <paramref name="id"/>: the very vertex it is, or -1.</summary>
        private Point SampleSide(ref Making m, in Old old, int* ids, int side, float t, out int id)
        {
            var n = SideLevel(ids, side, old.Level);
            var x = t * n;
            var k = math.min((int)(x + 1e-4f), n);
            id = ids[OnSide(side, k * old.Level / n, old.Level)];
            var p = Drawing(ref m, old.Of, id);
            if (x - k < 1e-3f) return *p;
            id = -1;
            return *p * (1f - (x - k)) + *Drawing(ref m, old.Of, ids[OnSide(side, (k + 1) * old.Level / n, old.Level)]) * (x - k);
        }

        // ---------------------------------------------------------------- setting out

        private static bool Alike(in TerrainVertex a, in TerrainVertex b) =>
            math.lengthsq(math.normalizesafe(a.Normal) - math.normalizesafe(b.Normal)) < 1e-6f && a.Color.r == b.Color.r && a.Color.g == b.Color.g && a.Color.b == b.Color.b && a.Color.a == b.Color.a &&
            math.lengthsq(a.WeightsA - b.WeightsA) + math.lengthsq(a.WeightsB - b.WeightsB) < 1e-6f;

        /// <summary>A vertex that sets out from this now.</summary>
        private TerrainEaseVertex Leave(in TerrainVertex v, in Point from)
        {
            // (There already: it stays, as the copy of it that another chunk draws does.)
            if (math.distancesq(from.At, v.Position) < 1e-9f)
            {
                var to = Arrived(v);
                if (math.lengthsq(from.Light - to.Light) < 1e-5f && math.lengthsq(from.Shape - to.Shape) < 1e-4f &&
                    math.lengthsq(from.Loose - to.Loose) + math.lengthsq(from.A - to.A) + math.lengthsq(from.B - to.B) < 1e-5f) return Still(v);
            }

            return new TerrainEaseVertex { From = new float4(from.At, Now), Look = Pack(from) };
        }

        private static TerrainEaseVertex Still(in TerrainVertex v) => new TerrainEaseVertex { From = new float4(v.Position, TerrainEase.LongAgo) };

        private static TerrainLook Pack(in Point p) => new TerrainLook
        {
            Look = TerrainEase.PackLook(p.Loose, p.Light, p.Shape), WeightsA = p.A, WeightsB = p.B, // (however long those two are)
        };

        private const int Unset = -2, Last = -1;

        /// <summary>
        /// The vertex on its way: itself — or, if it is settled already to set out from elsewhere, a copy of it. (Where ground rose beside a face that stays both have
        /// the same corner to go to, but not from the same place.) <paramref name="of"/>: the old vertex it goes on from, or -1.
        /// <paramref name="came"/>: when it came into sight, if that is not long ago (<see cref="TerrainEase.Came"/>).
        /// </summary>
        private int Take(ref Making m, int v, in TerrainEaseVertex e, int of, float came)
        {
            if (m.Next[v] == Unset)
            {
                m.Next[v] = Last;
                m.Of[v] = of;
                m.Eases[v] = e;
                Mark(ref m, v, came);
                return v;
            }

            // (What it is drawn at now says all of its way: the ease goes by what is left of it.)
            var at = Drawing(ref m, m.Verts[v], e);
            for (var c = v;; c = m.Next[c])
            {
                if (of >= 0 && m.Of[c] == of) return c;
                var other = Drawing(ref m, m.Verts[v], m.Eases[c]);
                if (math.distancesq(at.At, other.At) < 4e-10f && math.lengthsq(at.Light - other.Light) < 1e-3f && math.abs(TerrainEase.CameAt(m.Verts[c].Normal, Now) - came) < 1e-2f) return c;
                if (m.Next[c] >= 0) continue;
                var id = m.Add();
                m.Verts[id] = m.Verts[v];
                m.Eases[id] = e;
                m.Next[id] = Last;
                m.Of[id] = of;
                m.Next[c] = id;
                Mark(ref m, id, came);
                return id;
            }
        }

        /// <summary>A vertex's light says since when it is there, by its length (<see cref="TerrainEase.Came"/>).</summary>
        private static void Mark(ref Making m, int v, float came)
        {
            ref var to = ref m.Verts[v];
            if (came > 0f) to.Normal = TerrainEase.Came(to.Normal, came);
            else if (math.abs(math.lengthsq(to.Normal) - 1f) > 1e-5f) to.Normal = math.normalizesafe(to.Normal, new float3(0f, 1f, 0f));
        }

        private static int Key(ref Making m, Was* was, int id) => ((int)(was - m.Around) << 24) | id;

        /// <summary>The vertex is an old one: on it goes from where it is drawn — or, going where it was going, exactly as it was (so does the copy of it in a chunk not drawn anew).</summary>
        private int Stay(ref Making m, int v, Was* was, int id)
        {
            var key = Key(ref m, was, id);
            if (m.Next[v] != Unset && m.Of[v] == key) return v;
            var to = m.Verts[v];
            var old = was->Verts[id];
            var came = TerrainEase.CameAt(old.Normal, Now);
            if (!math.all(math.abs(old.Position + was->Origin - to.Position) < 4e-5f) || !Alike(old, to)) return Take(ref m, v, Leave(to, *Drawing(ref m, was, id)), key, came);
            var e = was->Eases[id];
            if (e.From.w > TerrainEase.LongAgo) e.From.xyz += was->Origin;
            else e = Still(to);
            return Take(ref m, v, e, key, came);
        }

        /// <summary>Points of a side drawn coarser fall together: what one is drawn with the others are.</summary>
        private static void Together(int points, int* ids, int* now)
        {
            for (var i = 0; i < points; i++)
            for (var k = 0; now[i] < 0 && k < points; k++)
                if (ids[k] == ids[i]) now[i] = now[k];
        }

        /// <summary>The face is drawn with these vertices (<paramref name="now"/>) in place of its own.</summary>
        private static void Redraw(ref Making m, int f, int points, int* ids, int* now)
        {
            var same = true;
            for (var i = 0; i < points; i++) same &= now[i] == ids[i];
            if (same) return;
            for (int* t = m.Tris.Ptr + m.Faces.Ptr[f].y, end = m.Tris.Ptr + m.Faces.Ptr[f + 1].y; t < end; t++)
            {
                var i = 0;
                while (i < points - 1 && ids[i] != *t) i++;
                *t = now[i];
            }
        }

        /// <summary><see cref="Making.Old"/>: the face is as it was, and its points have set out with it (<see cref="Copied"/>).</summary>
        private const int Settled = -2;

        private void SetOut(ref Making m)
        {
            var own = m.Own;
            m.Whole = m.Count;
            m.Told = Cleared<int>(m.Whole);
            m.Foot = Cleared<int2>(m.Whole);
            BeginRows(ref m);
            for (var f = 0; f < m.Faces.Length - 1; f++)
            {
                var o = m.Old.Ptr[f];
                if (o == Settled) continue;
                if (o < 0) Come(ref m, f);
                else Stay(ref m, f, new Old { Of = own, Face = own->Faces[o], Level = LevelOf(own->Faces, o) });
            }

            for (var i = 0; i < m.Went.Length; i++)
            {
                var face = own->Faces[m.Went.Ptr[i]];
                var at = face.x >> FaceShift;
                Leave(ref m, new Old { Of = own, Face = face, Level = LevelOf(own->Faces, m.Went.Ptr[i]) }, m.First + new int3(at / 3 % ChunkSize, at / 3 / (ChunkSize * ChunkSize), at / 3 / ChunkSize % ChunkSize), at % 3, false, 0);
            }

            for (var i = 0; i < own->GoneCount; i++)
            {
                var face = own->Gone[i];
                var at = face.x >> FaceShift;
                var points = (own->Gone[i + 1].y - face.y) / 6;
                Leave(ref m, new Old { Of = own, Face = face.xy, Level = points == 1 ? 1 : points == 4 ? 2 : 4 }, m.First + new int3((at >> 2) & 255, (at >> 18) & 255, (at >> 10) & 255) - 64, at & 3, true, face.zw);
            }

        }

        /// <summary>A face that was drawn before and still is.</summary>
        private void Stay(ref Making m, int f, in Old old)
        {
            var level = LevelOf(m.Faces.Ptr, f);
            var points = (level + 1) * (level + 1);
            int* ids = stackalloc int[25], was = stackalloc int[25], now = stackalloc int[25];
            Read(m.Tris.Ptr, m.Faces.Ptr[f], level, ids);
            Read(old.Of->Index, old.Face, old.Level, was);
            var same = level == old.Level;
            for (var side = 0; side < 4 && same; side++) same = SideLevel(ids, side, level) == SideLevel(was, side, level);
            if (same)
                for (var i = 0; i < points; i++) now[i] = Stay(ref m, ids[i], old.Of, was[i]);
            else
            {
                for (var i = 0; i < points; i++) now[i] = -1;
                for (var side = 0; side < 4; side++) StaySide(ref m, ids, now, level, side, old, was, side);
                Together(points, ids, now);
                var seen = stackalloc Point*[25];
                if (level > 1) Read(ref m, old, was, seen);
                for (var i = 1; i < level; i++)
                for (var j = 1; j < level; j++)
                {
                    var id = ids[i * (level + 1) + j];
                    var near = was[(i * old.Level + level / 2) / level * (old.Level + 1) + (j * old.Level + level / 2) / level];
                    now[i * (level + 1) + j] = Take(ref m, id, Leave(m.Verts[id], Sample(old, seen, i * (float)old.Level / level, j * (float)old.Level / level)), -1, TerrainEase.CameAt(old.Of->Verts[near].Normal, Now));
                }
            }

            Redraw(ref m, f, points, ids, now);
        }

        /// <summary>A side of a face is the side <paramref name="oldSide"/> of an old one.</summary>
        private void StaySide(ref Making m, int* ids, int* now, int level, int side, in Old old, int* was, int oldSide)
        {
            var n = SideLevel(ids, side, level);
            for (var q = 0; q <= n; q++)
            {
                var at = OnSide(side, q * level / n, level);
                if (now[at] >= 0) continue;
                var p = SampleSide(ref m, old, was, oldSide, (float)q / n, out var exact);
                now[at] = exact >= 0 ? Stay(ref m, ids[at], old.Of, exact)
                    : Take(ref m, ids[at], Leave(m.Verts[ids[at]], p), -1, TerrainEase.CameAt(old.Of->Verts[was[OnSide(oldSide, (q * old.Level + n / 2) / n, old.Level)]].Normal, Now));
            }
        }

        // ---------------------------------------------------------------- a face that was not drawn before

        /// <summary>The first of the two cells whose corners a side of the face at p lies between; <paramref name="e"/>: the axis the other is the next one along.</summary>
        private static int3 SideOf(int3 p, int axis, int side, out int e)
        {
            int u = (axis + 1) % 3, w = (axis + 2) % 3;
            e = side < 2 ? u : w;
            p[u] -= side == 3 ? 0 : 1;
            p[w] -= side == 1 ? 0 : 1;
            return p;
        }

        private void Come(ref Making m, int f)
        {
            var face = m.Faces.Ptr[f];
            var level = LevelOf(m.Faces.Ptr, f);
            int* ids = stackalloc int[25], now = stackalloc int[25];
            Read(m.Tris.Ptr, face, level, ids);
            int key = face.x >> FaceShift, axis = key % 3, cell = key / 3;
            var low = (face.x & Low) != 0;
            var p = m.First + new int3(cell % ChunkSize, cell / (ChunkSize * ChunkSize), cell / ChunkSize % ChunkSize);
            var ground = p;
            if (!low) ground[axis] += 1;
            if (WasSolid(ref m, ground)) DugFree(ref m, p, axis, low, level, ids, now);
            else Rise(ref m, p, axis, low, level, ids, now);
            Redraw(ref m, f, (level + 1) * (level + 1), ids, now);
        }

        /// <summary>A point inside a face that is stretched between its four sides.</summary>
        private static Point Stretched(Point** p, int n, int i, int j)
        {
            float s = (float)i / n, t = (float)j / n;
            return *p[OnSide(0, i, n)] * (1f - t) + *p[OnSide(1, i, n)] * t + *p[OnSide(2, j, n)] * (1f - s) + *p[OnSide(3, j, n)] * s
                   + *p[CornerAt(0, n)] * (-(1f - s) * (1f - t)) + *p[CornerAt(1, n)] * (-s * (1f - t)) + *p[CornerAt(2, n)] * (-s * t) + *p[CornerAt(3, n)] * (-(1f - s) * t);
        }

        /// <summary>A vertex that has set out, as it is drawn now (worked out once: the faces round it ask). <paramref name="room"/>: for that of a copy, which only one does.</summary>
        private Point* Seen(ref Making m, int v, Point* room)
        {
            if (m.Points == null)
            {
                m.Points = Room<Point>(m.Whole);
                m.Seen = Cleared<bool>(m.Whole);
            }

            if (v < m.Whole)
            {
                room = m.Points + v;
                if (m.Seen[v]) return room;
                m.Seen[v] = true;
            }

            *room = Drawing(ref m, m.Verts[v], m.Eases[v]);
            return room;
        }

        /// <summary>Ground that rises out of the old starts as that, a hair under it.</summary>
        private static Point Over(Point old, float deep = Skin)
        {
            old.At -= math.normalizesafe(old.Shape, new float3(0f, 1f, 0f)) * deep;
            return old;
        }

        /// <summary>It starts with the look of the old ground over it, and not out of that.</summary>
        private static void Under(ref Point from, in Point old)
        {
            var at = from.At;
            var n = math.normalizesafe(old.Shape, new float3(0f, 1f, 0f));
            from = old;
            from.At = at - n * math.max(0f, math.dot(at - old.At, n) + Skin);
        }

        // Ground dug free lies where it belongs from the first: the old skin over it goes down out of its way.

        private void DugFree(ref Making m, int3 p, int axis, bool low, int level, int* ids, int* now)
        {
            var points = (level + 1) * (level + 1);
            for (var i = 0; i < points; i++) now[i] = -1;
            for (var k = 0; k < 4; k++)
            {
                var at = CornerAt(k, level);
                now[at] = ComeCorner(ref m, CellOf(p, axis, k), ids[at]);
            }

            if (level == 1) return;
            for (var side = 0; side < 4; side++)
            {
                var c = SideOf(p, axis, side, out var e);
                ComeSide(ref m, ids, now, level, side, c, e);
            }

            // (Stretched between its sides, as those are drawn now: its curve and its relief come with the way it goes, out of sight they stood out of the old ground.)
            Together(points, ids, now);
            var drawn = stackalloc Point*[25];
            var own = stackalloc Point[25];
            for (var i = 0; i < points; i++)
                if (now[i] >= 0) drawn[i] = Seen(ref m, now[i], own + i);
            var opened = OpenedBy(ref m, p, axis);
            var known = opened->Far > 0;
            var old = opened->Was;
            var were = stackalloc int[25];
            var seen = stackalloc Point*[25];
            if (known) Read(ref m, old, were, seen);
            for (var i = 1; i < level; i++)
            for (var j = 1; j < level; j++)
            {
                var at = i * (level + 1) + j;
                var from = Stretched(drawn, level, i, j);
                if (known) Under(ref from, Sample(old, seen, i * (float)old.Level / level, j * (float)old.Level / level));
                now[at] = Take(ref m, ids[at], Leave(m.Verts[ids[at]], from), -1, 0f);
            }
        }

        /// <summary>A corner of a face dug free, in cell <paramref name="c"/>: where it belongs, or just under the old skin if it stood out of that — the faces whose places its own took say so.</summary>
        private int ComeCorner(ref Making m, int3 c, int v)
        {
            if (m.Told[v] != 0) return m.Told[v] - 1;
            int was = SamplesWere(ref m, c), now = Samples(ref m, c), id;
            if (IsJoint(was, now) && Had(ref m, c, was, now, out var own, out var corner)) id = Stay(ref m, v, own.Of, corner);
            else
            {
                var planes = stackalloc float3[24];
                int n = 0, nearest = int.MaxValue;
                var look = default(Point);
                for (var axis = 0; axis < 3; axis++)
                for (var k = 0; k < 4; k++)
                {
                    var p = c;
                    p[(axis + 1) % 3] += k & 1;
                    p[(axis + 2) % 3] += k >> 1;
                    var opened = OpenedBy(ref m, p, axis);
                    var far = opened->Far;
                    if (far == 0) continue;
                    var over = Drawing(ref m, opened->Was.Of, opened->Was.Corner(k));
                    planes[n++] = over->At;
                    planes[n++] = math.normalizesafe(over->Shape, new float3(0f, 1f, 0f));
                    if (far >= nearest) continue;
                    nearest = far;
                    look = *over;
                }

                if (n == 0) id = Take(ref m, v, Still(m.Verts[v]), -1, 0f); // (dug out of the deep: nothing sees it yet)
                else
                {
                    var at = m.Verts[v].Position;
                    for (var pass = 0; pass < 2; pass++)
                    for (var i = 0; i < n; i += 2)
                        at -= planes[i + 1] * math.max(0f, math.dot(at - planes[i], planes[i + 1]) + Skin);
                    look.At = at;
                    id = Take(ref m, v, Leave(m.Verts[v], look), -1, 0f);
                }
            }

            m.Told[v] = id + 1;
            return id;
        }

        /// <summary>The points between two corners, likewise.</summary>
        private void ComeSide(ref Making m, int* ids, int* now, int level, int side, int3 c, int e)
        {
            var n = SideLevel(ids, side, level);
            if (n == 1) return;
            if (m.Told[ids[OnSide(side, level / n, level)]] != 0)
            {
                for (var q = 1; q < n; q++) now[OnSide(side, q * level / n, level)] = m.Told[ids[OnSide(side, q * level / n, level)]] - 1;
                return;
            }

            var was = stackalloc int[25];
            if (HasSide(ref m, c, e, true) && HadSide(ref m, c, e, out var own, out var ownSide))
            {
                ReadSide(own.Of->Index, own.Face, own.Level, ownSide, was);
                StaySide(ref m, ids, now, level, side, own, was, ownSide);
            }
            else
            {
                // (The four faces round what the two cells share are those that have it.)
                int a = (e + 1) % 3, b = (e + 2) % 3;
                var nearest = int.MaxValue;
                Old over = default;
                var overSide = 0;
                for (var k = 0; k < 4; k++)
                {
                    int h = k >> 1, round = (k & 1) == 0 ? a : b;
                    var q = c;
                    q[e] += 1;
                    q[(k & 1) == 0 ? b : a] += h;
                    var opened = OpenedBy(ref m, q, round);
                    if (opened->Far == 0 || opened->Far >= nearest) continue;
                    nearest = opened->Far;
                    over = opened->Was;
                    overSide = (k & 1) == 0 ? 3 - h : 1 - h;
                }

                if (nearest < int.MaxValue) ReadSide(over.Of->Index, over.Face, over.Level, overSide, was);
                var ends = stackalloc Point[2];
                Point first = *Seen(ref m, now[OnSide(side, 0, level)], ends), last = *Seen(ref m, now[OnSide(side, level, level)], ends + 1);
                for (var q = 1; q < n; q++)
                {
                    var at = OnSide(side, q * level / n, level);
                    var t = (float)q / n;
                    var from = first * (1f - t) + last * t;
                    if (nearest < int.MaxValue) Under(ref from, SampleSide(ref m, over, was, overSide, t, out _));
                    now[at] = Take(ref m, ids[at], Leave(m.Verts[ids[at]], from), -1, 0f);
                }
            }

            for (var q = 1; q < n; q++)
            {
                var at = OnSide(side, q * level / n, level);
                m.Told[ids[at]] = now[at] + 1;
            }
        }

        // ---------------------------------------------------------------- one skin laid on the other
        // Where ground is gone the old skin falls until it meets the new one: each corner of its faces until it comes to a cell that has one, each side until there is one,
        // and what is between them until there is a face. What meets it where it is stays sewn to it, so the old skin stretches and never tears: a dent that deepens. (Faces
        // that went down each for itself, like lifts, opened steps along the grid all round a hole that has none: dark lines flashed over the lawn.)
        // It falls through what was ground until now and no farther: where that ends in air — the roof of a cave is broken through — there is nothing it could lie on. (A corner that fell on, through
        // the whole cave to its floor, drew the faces round it out into sheets and threads, for the next one held on to the rim of the hole.)
        // Where ground rose it is the same thing backwards: the new skin sets out lying on the old one, sewn to it where they meet.

        /// <summary>How many cells far a skin falls at most.</summary>
        private const int MostFall = 16;
        /// <summary>The ways it falls: against (odd) or along each axis in turn.</summary>
        private const int Down = 3, Up = 4;
        /// <summary>How deep (m) under the skin at the foot of a step what is laid over that lies.</summary>
        private const float Foot = Deep * 1.4f;

        private static int3 StepOf(int way)
        {
            var step = int3.zero;
            step[(way - 1) >> 1] = (way & 1) == 0 ? 1 : -1;
            return step;
        }

        /// <summary>The cell a corner of the face at p lies in: a, b, c, d, the way round it.</summary>
        private static int3 CellOf(int3 p, int axis, int corner)
        {
            p[(axis + 1) % 3] -= corner == 0 || corner == 3 ? 1 : 0;
            p[(axis + 2) % 3] -= corner < 2 ? 1 : 0;
            return p;
        }

        private static int CornerAt(int corner, int level) => (corner == 1 || corner == 2 ? level * (level + 1) : 0) + (corner > 1 ? level : 0);

        /// <summary>The two corners a side lies between.</summary>
        private static int2 EndsOf(int side) => side == 0 ? new int2(0, 1) : side == 1 ? new int2(3, 2) : side == 2 ? new int2(0, 3) : new int2(1, 2);

        /// <summary>
        /// Where a point of a face that is laid over steps lies on what is under it: the outermost ones at the foot of the step to a side that is held higher
        /// (not <paramref name="first"/>, <paramref name="last"/>: the side at that end lies as low as the rest).
        /// </summary>
        private static float Turned(int k, int level, bool first, bool last) =>
            level < 4 ? (float)k / level : k == 1 ? first ? 0.25f : 0f : k == 3 ? last ? 0.75f : 1f : 0.5f;

        /// <summary>Whether a skin, the old one or the new, has a side between a cell and the next one along <paramref name="e"/>: the four samples round it are not all alike.</summary>
        private bool HasSide(ref Making m, int3 c, int e, bool old)
        {
            int beyond = e == 0 ? 0xAA : e == 1 ? 0xCC : 0xF0, ground = (old ? SamplesWere(ref m, c) : Samples(ref m, c)) & beyond;
            return ground != 0 && ground != beyond;
        }

        /// <summary>
        /// A face of ground that rose sets out lying on the old skin, a hair under it: each of its corners comes out of the first cell under it that had one, each of its
        /// sides out of such a side, and what is between them out of the face it stands on.
        /// </summary>
        private void Rise(ref Making m, int3 p, int axis, bool low, int n, int* ids, int* now)
        {
            const int open = -2;
            var points = (n + 1) * (n + 1);
            var from = stackalloc Point[25];
            int* of = stackalloc int[25], was = stackalloc int[25], corners = stackalloc int[4], sides = stackalloc int[4]; // (of: the old vertex it goes on from, or -1)
            var since = stackalloc float[25]; // (when what it comes out of came into sight itself)
            for (var i = 0; i < points; i++) of[i] = open;
            for (var k = 0; k < 4; k++)
            {
                var at = CornerAt(k, n);
                var foot = FootOf(ref m, CellOf(p, axis, k), ids[at]);
                corners[k] = foot.x - 1;
                of[at] = foot.x == 1 ? foot.y : -1;
                from[at] = foot.x < 0 ? Sprout(ref m, m.Verts[ids[at]], CellOf(p, axis, k)) : Over(*Drawing(ref m, m.Around + (foot.y >> 24), foot.y & 0xFFFFFF), foot.x == 1 ? 0f : Skin);
                since[at] = foot.x < 0 ? 0f : TerrainEase.CameAt(m.Around[foot.y >> 24].Verts[foot.y & 0xFFFFFF].Normal, Now);
            }

            for (var side = 0; side < 4 && n > 1; side++)
            {
                var c = SideOf(p, axis, side, out var e);
                var drawn = SideLevel(ids, side, n);
                var ends = EndsOf(side);
                int first = CornerAt(ends.x, n), last = CornerAt(ends.y, n), most = e == 1 ? 0 : Reach, far = 0;
                while (far <= most && !HasSide(ref m, c, e, true))
                {
                    far++;
                    c.y--;
                }

                Old old = default;
                var oldSide = 0;
                var known = drawn > 1 && far <= most && HadSide(ref m, c, e, out old, out oldSide);
                if (known) ReadSide(old.Of->Index, old.Face, old.Level, oldSide, was);
                sides[side] = far <= most ? far : -1;
                for (var q = 1; q < drawn; q++)
                {
                    var at = OnSide(side, q * n / drawn, n);
                    var t = (float)q / drawn;
                    of[at] = -1;
                    since[at] = 0f;
                    if (!known)
                    {
                        from[at] = from[first] * (1f - t) + from[last] * t;
                        continue;
                    }

                    if (far == 0)
                    {
                        from[at] = SampleSide(ref m, old, was, oldSide, t, out var same);
                        if (same >= 0) of[at] = Key(ref m, old.Of, same);
                    }
                    else
                    {
                        t = Turned(q, drawn, corners[ends.x] == far, corners[ends.y] == far);
                        from[at] = Over(SampleSide(ref m, old, was, oldSide, t, out _), t == 0f || t == 1f ? Foot : Skin);
                    }

                    since[at] = CameAt(old, was[OnSide(oldSide, (int)math.round(t * old.Level), old.Level)]);
                }

                // (Points of a side drawn coarser fall together.)
                for (var i = 1; i < n; i++)
                {
                    var at = OnSide(side, i, n);
                    for (var k = 0; k <= n && of[at] == open; k++)
                    {
                        var other = OnSide(side, k, n);
                        if (of[other] == open || ids[other] != ids[at]) continue;
                        from[at] = from[other];
                        of[at] = of[other];
                        since[at] = since[other];
                    }
                }
            }

            // The face it came out of lies into the ground along its axis, with nothing but ground between.
            var into = int3.zero;
            into[axis] = low ? -1 : 1;
            var ground = low ? p : p + into;
            var floor = 0;
            Old under = default;
            for (var far = 1; far <= Reach && floor == 0; far++)
            {
                ground += into;
                if (!Solid(ref m, ground)) break;
                if (WasSolid(ref m, ground)) floor = Find(ref m, p + into * far, axis, low, out under) ? far : -1;
            }

            var lies = axis == 1 && low && floor > 0;
            var seenUnder = stackalloc Point*[25];
            if (floor > 0) Read(ref m, under, was, seenUnder);
            var outline = stackalloc Point*[25];
            for (var i = 0; i < points && !lies; i++) outline[i] = from + i;
            for (var i = 1; i < n; i++)
            for (var j = 1; j < n; j++)
            {
                var at = i * (n + 1) + j;
                of[at] = -1;
                since[at] = 0f;
                if (!lies)
                {
                    from[at] = Stretched(outline, n, i, j);
                    continue;
                }

                float s = Turned(i, n, sides[2] == floor, sides[3] == floor), t = Turned(j, n, sides[0] == floor, sides[1] == floor);
                from[at] = Over(Sample(under, seenUnder, s * under.Level, t * under.Level), s == 0f || s == 1f || t == 0f || t == 1f ? Foot : Skin);
                since[at] = CameAt(under, under.At((int)math.round(s * under.Level), (int)math.round(t * under.Level)));
            }

            // What lies on that skin is seen from the first: a point on the face it came out of, or all of it if it is folded up on a side of that. What spans a step or the
            // mouth of a hollow stands back until it has gone most of its way: the old skin is there yet.
            Point a = from[CornerAt(0, n)], b = from[CornerAt(1, n)], c4 = from[CornerAt(2, n)], d = from[CornerAt(3, n)];
            var close = IsFolded(a.At, b.At, c4.At, d.At);
            if (!close && !lies && floor > 0)
            {
                var middle = n > 1 ? from[n / 2 * (n + 2)].At : (a.At + b.At + c4.At + d.At) * 0.25f;
                close = math.dot(PlaceOf(under, seenUnder, under.Level * 0.5f, under.Level * 0.5f) - middle, into) < 0.06f;
            }

            var on = 0; // (which of its corners, then of its sides, lie as low as what it came out of)
            for (var k = 0; k < 4 && lies; k++) on |= (corners[k] == floor ? 1 << k : 0) | (n > 1 && sides[k] == floor ? 16 << k : 0);
            for (var i = 0; i <= n; i++)
            for (var j = 0; j <= n; j++)
            {
                var at = i * (n + 1) + j;
                bool endI = i == 0 || i == n, endJ = j == 0 || j == n;
                var seen = close || (lies && (endI && endJ ? on >> (i == 0 ? j == 0 ? 0 : 3 : j == 0 ? 1 : 2) : endI ? on >> (i == 0 ? 6 : 7) : endJ ? on >> (j == 0 ? 4 : 5) : 1) % 2 != 0);
                now[at] = seen && of[at] >= 0 ? Stay(ref m, ids[at], m.Around + (of[at] >> 24), of[at] & 0xFFFFFF)
                    : Take(ref m, ids[at], Leave(m.Verts[ids[at]], from[at]), -1, seen ? math.max(Close, since[at]) : Now);
            }
        }

        /// <summary>When a face would have come that is a hand's breadth out of sight now (<see cref="TerrainEase.StandsBack"/>).</summary>
        private float Close => Now - TerrainEase.CameSeconds * 0.55f;

        /// <summary>When a vertex of an old face came into sight, if that is not long ago.</summary>
        private float CameAt(in Old old, int id) => TerrainEase.CameAt(old.Of->Verts[id].Normal, Now);

        private static bool IsFolded(float3 a, float3 b, float3 c, float3 d)
        {
            const float near = 0.05f * 0.05f;
            return (math.distancesq(a, d) < near && math.distancesq(b, c) < near) || (math.distancesq(a, b) < near && math.distancesq(d, c) < near);
        }

        /// <summary>The old corner that one of ground that rose comes out of (<see cref="Making.Foot"/>).</summary>
        private int2 FootOf(ref Making m, int3 c, int v)
        {
            var foot = m.Foot[v];
            for (var far = 0; far <= Reach && foot.x == 0; far++, c.y--)
            {
                var was = SamplesWere(ref m, c);
                if (was == 0 || was == 255) continue;
                foot = Had(ref m, c, was, Samples(ref m, c), out var old, out var id) ? new int2(far + 1, Key(ref m, old.Of, id)) : new int2(-1, 0);
            }

            if (foot.x == 0) foot.x = -1;
            m.Foot[v] = foot;
            return foot;
        }

        /// <summary>Ground out of nowhere: it grows from its middle.</summary>
        private Point Sprout(ref Making m, in TerrainVertex v, int3 c)
        {
            var from = Arrived(v);
            var middle = float3.zero;
            var sum = 0f;
            for (var k = 0; k < 8; k++)
            {
                var s = c + Offset(k);
                if (!Solid(ref m, s)) continue;
                middle += s;
                sum++;
            }

            if (sum > 0f) from.At = middle / sum * VoxelSize;
            return from;
        }

        // ---------------------------------------------------------------- the new skin of any chunk, as the grid tells it

        /// <summary>The corner of the new skin in a cell.</summary>
        private struct Corner
        {
            public int3 Cell;
            /// <summary>As the mesher has it …</summary>
            public TerrainVertex Bare;
            /// <summary>… and as it is drawn once it has arrived.</summary>
            public TerrainVertex Drawn;
            /// <summary>From the former so far into the ground that it is <see cref="Deep"/> under each face round it that what falls that way meets.</summary>
            public float3 Into;

            /// <summary>Out of sight under the ground there, with its look.</summary>
            public TerrainVertex Buried
            {
                get
                {
                    var v = Drawn;
                    v.Position = Bare.Position + Into;
                    return v;
                }
            }
        }

        private const byte NoCorner = 255;
        private const int AsDrawn = 0;

        /// <summary>(<paramref name="way"/>: the way what comes to lie there falls: only then is it said how deep that lies — <see cref="AsDrawn"/>: nothing does, what is drawn there is asked for.)</summary>
        private Corner* CornerOf(ref Making m, int3 c, int way)
        {
            if (m.Corners == null)
            {
                m.Corners = Room<Corner>(512);
                m.Ways = Room<byte>(512);
                UnsafeUtility.MemSet(m.Ways, NoCorner, 512);
            }

            var at = (c.x & 7) | (c.y & 7) << 3 | (c.z & 7) << 6;
            var corner = m.Corners + at;
            if (m.Ways[at] == NoCorner || !math.all(corner->Cell == c))
            {
                m.Ways[at] = 0;
                corner->Cell = c;
                var own = CornerIn(m, c);
                if (own >= 0)
                {
                    corner->Drawn = corner->Bare = Unmarked(m.Verts[own]);
                    corner->Bare.Position = m.BareAt[own];
                    corner->Bare.Normal = m.BareLit[own];
                }
                else
                {
                    corner->Drawn = corner->Bare = Vertical(c);
                    Place(ref corner->Drawn, float3.zero);
                }
            }

            if (way == AsDrawn || m.Ways[at] == way) return corner;
            m.Ways[at] = (byte)way;
            corner->Into = Into(m, c, -StepOf(way));
            return corner;
        }

        /// <summary>A vertex without what the length of its normal says (<see cref="Mark"/>).</summary>
        private static TerrainVertex Unmarked(TerrainVertex v)
        {
            if (math.abs(math.lengthsq(v.Normal) - 1f) > 1e-5f) v.Normal = math.normalizesafe(v.Normal, new float3(0f, 1f, 0f));
            return v;
        }

        /// <summary>
        /// From the vertex of a cell so far into the ground that it is <see cref="Deep"/> under each face round it. (Not those that look away from where what falls comes from,
        /// <paramref name="up"/>: where the ground hangs over a little, a hand's breadth of air lies between two of them, and there is no place under both.)
        /// </summary>
        private float3 Into(in Making m, int3 c, float3 up)
        {
            var into = float3.zero;
            var planes = stackalloc float3[12];
            var count = 0;
            var at = c - m.First + 1;
            var side = ChunkSize + 2;
            var near = m.Slots != null && math.all(at >= 0) && math.all(at <= ChunkSize); // (the faces round it are worked out already)
            for (var axis = 0; axis < 3; axis++)
            for (var k = 0; k < 4; k++)
            {
                var o = int3.zero;
                o[(axis + 1) % 3] = k & 1;
                o[(axis + 2) % 3] = k >> 1;
                var p = c + o;
                if (!FaceAt(p, axis, out var low)) continue;
                float3 n;
                if (near)
                {
                    o += at;
                    n = m.Lit[m.Slots[(o.y * side + o.z) * side + o.x] * 3 + axis];
                }
                else
                {
                    int3 a = p, b = p, d = p;
                    a[(axis + 1) % 3]--;
                    a[(axis + 2) % 3]--;
                    b[(axis + 2) % 3]--;
                    d[(axis + 1) % 3]--;
                    if (!Has(a) || !Has(b) || !Has(p) || !Has(d)) continue;
                    n = math.cross(At(p) - At(a), At(d) - At(b)) * (low ? 1f : -1f);
                }

                var l = math.length(n);
                if (l < 0.1f || (low ? n[axis] : -n[axis]) <= 0f) continue; // (squashed or folded: it says nothing of where the ground is)
                n /= l;
                if (math.dot(n, up) > -0.2f) planes[count++] = n;
            }

            for (var pass = 0; pass < 4; pass++)
            for (var i = 0; i < count; i++)
                into -= planes[i] * math.max(0f, Deep + math.dot(into, planes[i]));
            return into * math.min(1f, Deep * 2.5f / math.max(math.length(into), 1e-6f)); // (two faces back to back: there is no such place, however far)
        }

        /// <summary>A vertex of the new ground from what the grid says of its cell (as the mesher weighs it): one this chunk has none of its own of.</summary>
        private TerrainVertex Vertical(int3 c)
        {
            var layers = stackalloc float[8];
            for (var i = 0; i < 8; i++) layers[i] = 0f;
            float loose = 0f, bound = 0f, sum = 0f;
            var slope = float3.zero;
            for (var k = 0; k < 8; k++)
            {
                var o = new int3(k & 1, (k >> 1) & 1, k >> 2);
                var i = Idx(math.min(c + o, new int3(SizeX, SizeY, SizeZ) - 1));
                float d = Density[i], w = d + 8f;
                slope -= (new float3(o) * 2f - 1f) * d;
                layers[math.min((int)Material[i], 7)] += w;
                if ((Loose[i] & GroundFlags.Loose) != 0) loose += w;
                if ((Loose[i] & GroundFlags.Stable) != 0) bound += w;
                sum += w;
            }

            return new TerrainVertex
            {
                Position = At(c) * VoxelSize, Normal = Smooth(c, math.normalizesafe(slope, new float3(0f, 1f, 0f))),
                Color = new Color32(TerrainDetail.LooseByte(bound / sum), 0, 0, TerrainDetail.LooseByte(loose / sum)),
                WeightsA = new float4(layers[0], layers[1], layers[2], layers[3]) / sum, WeightsB = new float4(layers[4], layers[5], layers[6], layers[7]) / sum,
            };
        }

        /// <summary>Gives a point of the new ground its light and its shape's normal as they are drawn there; returns how far the relief stands off.</summary>
        private float3 Dress(ref TerrainVertex v)
        {
            Shape(ref v);
            return Relief > 0f ? Rough(ref v) : float3.zero;
        }

        /// <summary>… without the relief: what lies under the ground nobody sees.</summary>
        private static void Shape(ref TerrainVertex v)
        {
            var shape = TerrainEase.PackNormal(v.Normal);
            v.Color.g = (byte)math.round(shape.x * 255f);
            v.Color.b = (byte)math.round(shape.y * 255f);
        }

        /// <summary>Puts a point (<paramref name="bow"/>: how far it is off the straight line or face already) where it is drawn.</summary>
        private void Place(ref TerrainVertex v, float3 bow) => v.Position += Near(bow + Dress(ref v)) - bow;

        private static TerrainVertex Between(in TerrainVertex a, in TerrainVertex b, float t)
        {
            var s = 1f - t;
            return new TerrainVertex
            {
                Position = a.Position * s + b.Position * t, Normal = math.normalizesafe(a.Normal * s + b.Normal * t, a.Normal), Color = Mix(a.Color, b.Color, a.Color, new float3(s, t, 0f)),
                WeightsA = a.WeightsA * s + b.WeightsA * t, WeightsB = a.WeightsB * s + b.WeightsB * t,
            };
        }

        /// <summary>How fine the side between a cell and the next one along <paramref name="e"/> is drawn (as EdgeLevel has it: a chunk draws the cells before it as well).</summary>
        private int LevelOfSide(int3 c, int e)
        {
            var d = c;
            d[e] += 1;
            if (!IsDug(c) && !IsDug(d)) return 1;
            int3 lo = math.max(c, d) / ChunkSize, hi = lo;
            for (var axis = 0; axis < 3; axis++)
                if (axis != e && (c[axis] + 1) % ChunkSize == 0) hi[axis] = (c[axis] + 1) / ChunkSize;
            hi = math.min(hi, new int3(ChunksX, ChunksY, ChunksZ) - 1);
            var level = 4;
            for (var y = lo.y; y <= hi.y; y++)
            for (var z = lo.z; z <= hi.z; z++)
            for (var x = lo.x; x <= hi.x; x++) level = math.min(level, math.max((int)Levels[(y * ChunksZ + z) * ChunksX + x], 1));
            return level;
        }

        /// <summary>A point of that side just as it is drawn once it has arrived: where this chunk draws it, its very vertex.</summary>
        private TerrainVertex PlacedOn(ref Making m, int3 c, int e, float t, int level)
        {
            var d = c;
            d[e] += 1;
            int p = CornerIn(m, c), q = CornerIn(m, d), points = 0, steps = 1;
            if (p >= 0 && q >= 0 && (m.Edges.Find(math.min(p, q), math.max(p, q), out points, out steps) || level == 1))
            {
                steps = math.max(steps, 1);
                var at = (int)math.floor(t * steps + 1e-4f);
                var rest = t * steps - at;
                var one = Unmarked(m.Verts[OnEdge(p, q, points, steps, at)]);
                return rest > 1e-3f ? Between(one, Unmarked(m.Verts[OnEdge(p, q, points, steps, at + 1)]), rest) : one;
            }

            Corner a = *CornerOf(ref m, c, AsDrawn), b = *CornerOf(ref m, d, AsDrawn);
            var k = (int)math.floor(t * level + 1e-4f);
            var part = t * level - k;
            var v = OnSide(a, b, k, level);
            return part > 1e-3f ? Between(v, OnSide(a, b, k + 1, level), part) : v;
        }

        /// <summary>The vertex at step <paramref name="k"/> of an edge that is drawn in <paramref name="steps"/>, from p to q (its points go from the lower of the two: <see cref="Side"/>).</summary>
        private static int OnEdge(int p, int q, int points, int steps, int k) => k <= 0 ? p : k >= steps ? q : points + (p < q ? k : steps - k) - 1;

        private TerrainVertex OnSide(in Corner a, in Corner b, int k, int level)
        {
            if (k <= 0) return a.Drawn;
            if (k >= level) return b.Drawn;
            var t = (float)k / level;
            var v = Between(a.Bare, b.Bare, t);
            var bow = Curve(a.Bare, b.Bare, t);
            v.Position += bow;
            Place(ref v, bow);
            return v;
        }

        /// <summary>The new ground at (s, t) of the face with these corners (a, b, c, d): whichever way it is cut, no higher than it is drawn; lit as it is there.</summary>
        private TerrainVertex Lying(TerrainVertex* c, float s, float t)
        {
            float wa = (1f - s) * (1f - t), wb = s * (1f - t), wc = s * t, wd = (1f - s) * t;
            var normal = math.normalizesafe(c[0].Normal * wa + c[1].Normal * wb + c[2].Normal * wc + c[3].Normal * wd, c[0].Normal);
            var one = s >= t ? c[0].Position * (1f - s) + c[1].Position * (s - t) + c[2].Position * t : c[0].Position * (1f - t) + c[2].Position * s + c[3].Position * (t - s);
            var other = s + t <= 1f ? c[0].Position * (1f - s - t) + c[1].Position * s + c[3].Position * t : c[2].Position * (s + t - 1f) + c[1].Position * (1f - t) + c[3].Position * (1f - s);
            var v = new TerrainVertex
            {
                Position = math.dot(one - other, normal) < 0f ? one : other, Normal = normal,
                Color = new Color32((byte)(c[0].Color.r * wa + c[1].Color.r * wb + c[2].Color.r * wc + c[3].Color.r * wd + 0.5f), 0, 0,
                    (byte)(c[0].Color.a * wa + c[1].Color.a * wb + c[2].Color.a * wc + c[3].Color.a * wd + 0.5f)),
                WeightsA = c[0].WeightsA * wa + c[1].WeightsA * wb + c[2].WeightsA * wc + c[3].WeightsA * wd,
                WeightsB = c[0].WeightsB * wa + c[1].WeightsB * wb + c[2].WeightsB * wc + c[3].WeightsB * wd,
            };
            Shape(ref v);
            return v;
        }

        /// <summary>The vertex of the new ground nearest to a point.</summary>
        private bool Nearest(float3 at, out int3 cell)
        {
            var middle = (int3)math.floor(at / VoxelSize);
            var best = float.MaxValue;
            cell = middle;
            for (var y = -2; y <= 2; y++)
            for (var z = -1; z <= 1; z++)
            for (var x = -1; x <= 1; x++)
            {
                var c = middle + new int3(x, y, z);
                if (!Has(c)) continue;
                var far = math.distancesq(At(c) * VoxelSize, at);
                if (far >= best) continue;
                best = far;
                cell = c;
            }

            return best < float.MaxValue;
        }

        // ---------------------------------------------------------------- a face that is no more

        // Where it is going (the last two numbers of its record): it is Covered, it shrinks into a Speck — or it is laid on the new skin: how each of its corners fell, and
        // each of its sides: a byte each, the way in the lowest three bits (0: it is sewn to the new skin where it is) and how far in the next four.
        // OutOfWall, in the first: it fell on its face although that looks aside: its ground was taken out from there. And in the highest bits of the sides': how far the face
        // lies that it fell on, if it fell on one.
        private const int Covered = -1, Speck = -2, OutOfWall = 128;

        /// <summary>A face that is no more: its ground is gone and it goes down out of the way of the new, or there is ground over it and it stays until that hides it.</summary>
        private void Leave(ref Making m, in Old old, int3 p, int axis, bool again, int2 way)
        {
            var ids = stackalloc int[25];
            Read(old.Of->Index, old.Face, old.Level, ids);
            var last = Now;
            if (again)
            {
                last = 0f;
                for (var i = 0; i < (old.Level + 1) * (old.Level + 1); i++) last = math.max(last, TerrainEase.WentAt(old.Of->Verts[ids[i]].Normal));
            }

            if (Now - last >= GoneSeconds) return;
            var q = p;
            q[axis] += 1;
            var covered = Solid(ref m, p) && Solid(ref m, q);
            if (again && GoesOn(ref m, old, p, axis, way, covered))
            {
                if (covered || way.x == Speck || !IsThere(ref m, old, ids)) GoOn(ref m, old, ids, p, axis, way);
            }
            else if (covered && (!again || way.x == Covered)) Cover(ref m, old, ids, p, axis, again);
            else Sink(ref m, old, ids, p, axis, again, again && way.x == Covered ? 0 : way, covered);
        }

        /// <summary>
        /// Whether an old face that is no more goes on just as it was going: ground has come over it by now — that is deep enough —, or all of the new skin it is laid on, or sewn to,
        /// is as it was (then it would come to what it came to last time).
        /// </summary>
        private bool GoesOn(ref Making m, in Old old, int3 p, int axis, int2 way, bool covered)
        {
            if (way.x == Speck) return true;
            if (covered)
            {
                for (var k = 0; k < 4 && way.x == Covered; k++)
                {
                    var c = CellOf(p, axis, k);
                    if (Has(c) && !IsSame(m, c)) return false;
                }

                return true;
            }

            if (way.x == Covered) return false;
            for (var k = 0; k < 4; k++)
            {
                int it = (way.x >> (k * 8)) & 127, by = it & 7;
                var c = CellOf(p, axis, k);
                if (!IsSame(m, by == 0 ? c : c + StepOf(by) * (it >> 3))) return false;
            }

            for (var side = 0; side < 4; side++)
            {
                int it = (way.y >> (side * 8)) & 127, by = it & 7, far = it >> 3;
                if (by == 0 || far == 0) continue; // (sewn to its two corners, or laid between them)
                var c = SideOf(p, axis, side, out var e) + StepOf(by) * far;
                if (!IsSame(m, c)) return false;
                c[e] += 1;
                if (!IsSame(m, c)) return false;
            }

            var low = (old.Face.x & Low) != 0;
            var own = OwnWay(axis, low, way);
            if ((own - 1) >> 1 != axis) return true;
            var bed = BedOf(way);
            var step = StepOf(own);
            for (var far = 0; far <= bed; far++)
                if ((FaceAt(p + step * far, axis, out var now) && now == low) != (far == bed)) return false;
            for (var k = 0; k < 4; k++)
                if (!IsSame(m, CellOf(p + step * bed, axis, k))) return false;
            return true;
        }

        /// <summary>How far under its own place the face lies that it fell on.</summary>
        private static int BedOf(int2 way) => ((way.y >> 7) & 1) | ((way.y >> 14) & 2) | ((way.y >> 21) & 4) | ((way.y >> 28) & 8);

        /// <summary>Whether the vertex in a cell, and all that is drawn by it, is as it was when this chunk was drawn last.</summary>
        private bool IsSame(in Making m, int3 c)
        {
            var at = CornerIn(m, c);
            return at >= 0 && m.Same[at] != 0;
        }

        /// <summary>The way a face that is no more already was going.</summary>
        private static int OwnWay(int axis, bool low, int2 way) => axis == 1 ? low ? Down : Up : (way.x & OutOfWall) != 0 ? axis * 2 + (low ? 1 : 2) : Down;

        /// <summary>Whether all of an old face is where it is going: it is drawn no more then.</summary>
        private bool IsThere(ref Making m, in Old old, int* were)
        {
            for (var i = 0; i < (old.Level + 1) * (old.Level + 1); i++)
            {
                var from = old.Of->Eases[were[i]].From;
                if (from.w <= TerrainEase.LongAgo) continue;
                var left = LeftSince(ref m, from.w);
                if (math.distancesq(from.xyz, old.Of->Verts[were[i]].Position) * (left * left) >= 0.015f * 0.015f) return false;
            }

            return true;
        }

        /// <summary>Draws an old face on just as it was.</summary>
        private void GoOn(ref Making m, in Old old, int* were, int3 p, int axis, int2 way)
        {
            var ids = stackalloc int[25];
            for (var i = 0; i < (old.Level + 1) * (old.Level + 1); i++)
            {
                var id = ids[i] = m.Add();
                m.Verts[id] = old.Of->Verts[were[i]];
                m.Verts[id].Position += old.Of->Origin;
                m.Eases[id] = old.Of->Eases[were[i]];
                m.Eases[id].From.xyz += old.Of->Origin;
            }

            List(ref m, old, p, axis, ids, old.Level, way);
        }

        /// <summary>
        /// An old face with ground over it: it keeps to the old skin's joints with the new one, and lies a little deeper everywhere else. What came over it comes up from
        /// under it, so until that is seen this is.
        /// </summary>
        private void Cover(ref Making m, in Old old, int* were, int3 p, int axis, bool again)
        {
            var n = old.Level;
            int u = (axis + 1) % 3, w = (axis + 2) % 3;
            // How far each point has to go yet: corners first, then the points between them, then those inside.
            float3* off = stackalloc float3[25], own = stackalloc float3[25];
            for (var i = 0; i < (n + 1) * (n + 1); i++) own[i] = old.Of->Verts[were[i]].Position + old.Of->Origin;
            for (var k = 0; k < 4; k++)
            {
                var c = p;
                c[u] -= k & 1;
                c[w] -= k >> 1;
                var at = ((k & 1) == 0 ? n * (n + 1) : 0) + (k >> 1 == 0 ? n : 0);
                off[at] = Has(c) ? CornerOf(ref m, c, AsDrawn)->Drawn.Position - own[at] : again ? float3.zero : Arrived(old.Of, were[at]).Shape * -Deep;
            }

            for (var side = 0; side < 4 && n > 1; side++)
            {
                var c = SideOf(p, axis, side, out var e);
                int first = OnSide(side, 0, n), last = OnSide(side, n, n);
                var joint = IsSewn(ref m, c, e);
                var level = joint ? LevelOfSide(c, e) : 0;
                for (var q = 1; q < n; q++)
                {
                    int at = OnSide(side, q, n);
                    var t = (float)q / n;
                    if (joint) off[at] = PlacedOn(ref m, c, e, t, level).Position - own[at];
                    else off[at] = off[first] * (1f - t) + off[last] * t - (again ? float3.zero : Arrived(old.Of, were[at]).Shape * (Deep * 4f * t * (1f - t)));
                }
            }

            for (var i = 1; i < n; i++)
            for (var j = 1; j < n; j++)
            {
                float s = (float)i / n, t = (float)j / n;
                off[i * (n + 1) + j] = off[OnSide(0, i, n)] * (1f - t) + off[OnSide(1, i, n)] * t + off[OnSide(2, j, n)] * (1f - s) + off[OnSide(3, j, n)] * s
                                       - off[0] * ((1f - s) * (1f - t)) - off[n * (n + 1)] * (s * (1f - t)) - off[(n + 1) * (n + 1) - 1] * (s * t) - off[n] * ((1f - s) * t)
                                       - (again ? float3.zero : Arrived(old.Of, were[i * (n + 1) + j]).Shape * (Deep * 16f * s * (1f - s) * t * (1f - t)));
            }

            var ids = stackalloc int[25];
            for (var i = 0; i < (n + 1) * (n + 1); i++)
            {
                var v = old.Of->Verts[were[i]];
                var e = old.Of->Eases[were[i]];
                v.Position += old.Of->Origin;
                if (math.any(math.abs(off[i]) > 4e-5f) || e.From.w <= TerrainEase.LongAgo)
                {
                    v.Position += off[i];
                    var was = Drawing(ref m, old.Of, were[i]);
                    e = new TerrainEaseVertex { From = new float4(was->At, Now), Look = Pack(*was) };
                }
                else e.From.xyz += old.Of->Origin;

                ids[i] = m.Add();
                m.Verts[ids[i]] = v;
                m.Eases[ids[i]] = e;
            }

            Gone(ref m, old, were, p, axis, ids, n, Covered, again);
        }

        /// <summary>Lists a face that is no more, and draws it with these points.</summary>
        private void Gone(ref Making m, in Old old, int* were, int3 p, int axis, int* ids, int level, int2 way, bool again)
        {
            for (var i = 0; i <= level; i++)
            for (var j = 0; j <= level; j++)
            {
                // (What had only just come is as far out of sight as it still was.)
                var was = old.Of->Verts[were[(i * old.Level + level / 2) / level * (old.Level + 1) + (j * old.Level + level / 2) / level]].Normal;
                ref var v = ref m.Verts[ids[i * (level + 1) + j]];
                v.Normal = TerrainEase.Went(v.Normal, again ? TerrainEase.WentAt(was) : Now - TerrainEase.Phase(was, Now) * GoneSeconds);
            }

            List(ref m, old, p, axis, ids, level, way);
        }

        private static void List(ref Making m, in Old old, int3 p, int axis, int* ids, int level, int2 way)
        {
            var place = math.clamp(p - m.First + 64, 0, 255);
            m.Gone.Add(new int4((((place.y << 18) | (place.z << 10) | (place.x << 2) | axis) << FaceShift) | (old.Face.x & ((1 << FaceShift) - 1)), m.Tris.Length, way));
            Emit(ref m.Tris, ids, old.Face.x, level);
        }

        /// <summary>The way a face goes whose ground, at this sample, is gone: down. If there is still ground over that it was taken out from the side: into it. One that looked down goes up.</summary>
        private int WayOf(ref Making m, int3 ground, int axis, bool low)
        {
            if (axis == 1) return low ? Down : Up;
            for (var far = 1; far <= Reach; far++)
            {
                ground.y++;
                if (Solid(ref m, ground)) break;
                if (!WasSolid(ref m, ground)) return Down;
            }

            return axis * 2 + (low ? 1 : 2);
        }

        /// <summary>The way a corner of the old skin goes: down, if one of the faces round it does, or the shortest of theirs …</summary>
        private int WayOfCorner(ref Making m, int3 c)
        {
            int best = 0, nearest = int.MaxValue, was = SamplesWere(ref m, c), now = Samples(ref m, c);
            for (var axis = 0; axis < 3; axis++)
            for (var k = 0; k < 4; k++)
            {
                int p = EndOf(axis, k), q = p | (1 << axis);
                var low = ((was >> p) & 1) != 0;
                if (((was >> q) & 1) != 0 == low || ((now >> (low ? p : q)) & 1) != 0) continue;
                var way = WayOf(ref m, c + Offset(low ? p : q), axis, low);
                if (way == Down) return Down;
                if (way == best) continue;
                var far = FallOfCorner(ref m, c, way, 1);
                if (far < 0 || far >= nearest) continue;
                nearest = far;
                best = way;
            }

            return best == 0 ? Down : best;
        }

        /// <summary>… and the one between it and the next one along <paramref name="e"/>.</summary>
        private int WayOfSide(ref Making m, int3 c, int e)
        {
            int a = (e + 1) % 3, b = (e + 2) % 3, best = 0, nearest = int.MaxValue, was = SamplesWere(ref m, c), now = Samples(ref m, c);
            for (var k = 0; k < 4; k++)
            {
                var round = (k & 1) == 0 ? a : b;
                int p = (1 << e) | ((k >> 1) << ((k & 1) == 0 ? b : a)), q = p | (1 << round);
                var low = ((was >> p) & 1) != 0;
                if (((was >> q) & 1) != 0 == low || ((now >> (low ? p : q)) & 1) != 0) continue;
                var way = WayOf(ref m, c + Offset(low ? p : q), round, low);
                if (way == Down) return Down;
                if (way == best) continue;
                var far = FallOfSide(ref m, c, e, way, 1);
                if (far < 0 || far >= nearest) continue;
                nearest = far;
                best = way;
            }

            return best == 0 ? Down : best;
        }

        /// <summary>How far a corner falls until it comes to a cell the new skin has one in; -1: too far, or it would come out into what was air.</summary>
        private int FallOfCorner(ref Making m, int3 c, int way, int from)
        {
            var step = StepOf(way);
            c += step * from;
            for (var far = from; far < MostFall; far++, c += step)
            {
                if (SamplesWere(ref m, c) == 0) return -1;
                if (Has(c)) return far;
            }

            return -1;
        }

        /// <summary>
        /// How a corner of the old skin falls (<paramref name="e"/> 3), or the side between it and the next one along e: the way in the lowest three bits — 0: it stays, the new skin has one
        /// there —, and how far from the fourth on. Of a corner -1: there is none it could come to; a side is laid between its corners then. (The faces round it ask: worked out once.)
        /// </summary>
        private int FallOf(ref Making m, int3 c, int e)
        {
            const int kept = 8 * 8 * 8 * 4;
            if (m.Falls == null)
            {
                m.Falls = Room<int4>(kept);
                for (var i = 0; i < kept; i++) m.Falls[i] = int.MinValue;
            }

            var it = m.Falls + (((c.x & 7) | (c.y & 7) << 3 | (c.z & 7) << 6) * 4 + e);
            if (math.all(it->xyz == c)) return it->w;
            int way = 0, far = 0;
            if (e == 3)
            {
                if (!Has(c)) far = FallOfCorner(ref m, c, way = WayOfCorner(ref m, c), 1);
            }
            else if (!IsSewn(ref m, c, e)) far = math.max(FallOfSide(ref m, c, e, way = WayOfSide(ref m, c, e), 1), 0);
            *it = new int4(c, far < 0 ? -1 : way | far << 3);
            return it->w;
        }

        private bool IsSewn(ref Making m, int3 c, int e)
        {
            var d = c;
            d[e] += 1;
            return HasSide(ref m, c, e, false) && Has(c) && Has(d);
        }

        private int FallOfSide(ref Making m, int3 c, int e, int way, int from)
        {
            if ((way - 1) >> 1 == e) return -1; // (it falls along itself)
            var step = StepOf(way);
            c += step * from;
            for (var far = from; far < MostFall; far++, c += step)
            {
                if (SamplesWere(ref m, c) == 0) return -1;
                if (IsSewn(ref m, c, e)) return far;
            }

            return -1;
        }

        /// <summary>Lays an old face on the new skin: where each of its points comes to rest. False: there is nothing it could lie on.</summary>
        private bool Lay(ref Making m, in Old old, int* were, int3 p, int axis, bool again, int2 way, ref int n, TerrainVertex* goal, out int2 goes)
        {
            goes = 0;
            var low = (old.Face.x & Low) != 0;
            var ground = p;
            if (!low) ground[axis] += 1;
            var own = !again ? WayOf(ref m, ground, axis, low) : OwnWay(axis, low, way);
            var flat = (own - 1) >> 1 == axis; // (it falls on its face, not on an edge)
            var to = p;
            var all = -1;
            if (flat)
            {
                var step = StepOf(own);
                var bedWas = again ? BedOf(way) : 0; // (on its way down already: what it has passed is air by now)
                for (var far = again ? 0 : 1; far < MostFall && all < 0; far++)
                {
                    to = p + step * far;
                    if (FaceAt(to, axis, out var now) && now == low) all = own | far << 3;
                    else if (far > bedWas && !WasSolid(ref m, ground + step * far)) return false; // (out on the other side: a roof that was dug through)
                }

                if (all < 0) return false;
                if (axis != 1) goes.x = OutOfWall;
                var bedded = all >> 3;
                goes.y = (bedded & 1) << 7 | (bedded & 2) << 14 | (bedded & 4) << 21 | (bedded & 8) << 28;
            }

            var bends = !flat;
            int* corners = stackalloc int[4], sides = stackalloc int[4];
            var rests = stackalloc TerrainVertex[4];
            for (var k = 0; k < 4; k++)
            {
                var c = CellOf(p, axis, k);
                int it = again ? (way.x >> (k * 8)) & 127 : 0;
                if ((it & 7) == 0 && (it = FallOf(ref m, c, 3)) < 0) return false;
                int by = it & 7, far = it >> 3;
                var under = false;
                if (by != 0 && !Has(c + StepOf(by) * far))
                {
                    under = Samples(ref m, c + StepOf(by) * far) == 255; // (ground came over it: it lies deep enough)
                    if (!under && (far = FallOfCorner(ref m, c, by, far + 1)) < 0) return false;
                }

                corners[k] = by | far << 3;
                goes.x |= corners[k] << (k * 8);
                bends |= corners[k] != all;
                if (under)
                {
                    rests[k] = old.Of->Verts[were[CornerAt(k, old.Level)]];
                    rests[k].Position += old.Of->Origin;
                }
                else
                {
                    var corner = by == 0 ? CornerOf(ref m, c, AsDrawn) : CornerOf(ref m, c + StepOf(by) * far, by);
                    rests[k] = by == 0 ? corner->Drawn : corner->Buried;
                }
            }

            for (var side = 0; side < 4; side++)
            {
                var c = SideOf(p, axis, side, out var e);
                int it = again ? (way.y >> (side * 8)) & 127 : 0;
                var known = (it & 7) != 0;
                if (!known) it = FallOf(ref m, c, e);
                int by = it & 7, far = it >> 3;
                if (known && far > 0 && !IsSewn(ref m, c + StepOf(by) * far, e)) far = math.max(FallOfSide(ref m, c, e, by, far + 1), 0);
                sides[side] = by | far << 3;
                goes.y |= sides[side] << (side * 8);
                bends |= sides[side] != all;
            }

            if (bends) n = 4;
            for (var k = 0; k < 4; k++) goal[CornerAt(k, n)] = rests[k];
            for (var side = 0; side < 4 && n > 1; side++)
            {
                var c = SideOf(p, axis, side, out var e);
                int by = sides[side] & 7, far = sides[side] >> 3;
                var ends = EndsOf(side);
                if (by == 0)
                {
                    var level = LevelOfSide(c, e);
                    for (var q = 1; q < n; q++) goal[OnSide(side, q, n)] = PlacedOn(ref m, c, e, (float)q / n, level);
                }
                else if (far == 0)
                    for (var q = 1; q < n; q++) goal[OnSide(side, q, n)] = Between(rests[ends.x], rests[ends.y], (float)q / n);
                else
                {
                    c += StepOf(by) * far;
                    var d = c;
                    d[e] += 1;
                    Corner one = *CornerOf(ref m, c, by), two = *CornerOf(ref m, d, by);
                    for (var q = 1; q < n; q++)
                    {
                        var t = Turned(q, n, corners[ends.x] == sides[side], corners[ends.y] == sides[side]);
                        var v = Between(one.Bare, two.Bare, t);
                        Shape(ref v);
                        v.Position += math.lerp(one.Into, two.Into, t);
                        goal[OnSide(side, q, n)] = v;
                    }
                }
            }

            if (n == 1) return true;
            var bed = stackalloc TerrainVertex[4];
            var into = stackalloc float3[4];
            for (var k = 0; k < 4 && flat; k++)
            {
                var corner = CornerOf(ref m, CellOf(to, axis, k), own);
                bed[k] = corner->Bare;
                into[k] = corner->Into;
            }

            for (var i = 1; i < n; i++)
            for (var j = 1; j < n; j++)
            {
                TerrainVertex v;
                float s = (float)i / n, t = (float)j / n;
                if (flat)
                {
                    s = Turned(i, n, sides[2] == all, sides[3] == all);
                    t = Turned(j, n, sides[0] == all, sides[1] == all);
                    v = Lying(bed, s, t);
                    v.Position += into[0] * ((1f - s) * (1f - t)) + into[1] * (s * (1f - t)) + into[2] * (s * t) + into[3] * ((1f - s) * t);
                }
                else
                {
                    v = Between(goal[OnSide(0, i, n)], goal[OnSide(1, i, n)], t);
                    v.Position += goal[OnSide(2, j, n)].Position * (1f - s) + goal[OnSide(3, j, n)].Position * s
                                  - rests[0].Position * ((1f - s) * (1f - t)) - rests[1].Position * (s * (1f - t)) - rests[2].Position * (s * t) - rests[3].Position * ((1f - s) * t);
                }

                goal[i * (n + 1) + j] = v;
            }

            return true;
        }

        /// <summary>
        /// Draws an old face on, on its way under the new ground. <paramref name="again"/>: it was no more before this already (<paramref name="way"/>: where it was going)
        /// — it goes on as it was going if that still leads out of sight, and is drawn no more once it is there.
        /// </summary>
        private void Sink(ref Making m, in Old old, int* were, int3 p, int axis, bool again, int2 way, bool covered)
        {
            var n = old.Level;
            var goal = stackalloc TerrainVertex[25];
            var goes = way;
            var keep = again && covered; // (ground over it by now: that is deep enough)
            var seen = stackalloc Point*[25];
            if (!keep) Read(ref m, old, were, seen);
            if (!keep && (!again || way.x >= 0) && Lay(ref m, old, were, p, axis, again, way, ref n, goal, out goes))
            {
                keep = again && n == old.Level;
                var there = again;
                for (var i = 0; i <= n && (keep || there); i++)
                for (var j = 0; j <= n && (keep || there); j++)
                {
                    var at = goal[i * (n + 1) + j].Position;
                    keep = keep && math.distancesq(old.Of->Verts[were[i * (n + 1) + j]].Position + old.Of->Origin, at) < 0.01f * 0.01f;
                    there = there && math.distancesq(PlaceOf(old, seen, i * (float)old.Level / n, j * (float)old.Level / n), at) < 0.015f * 0.015f;
                }

                if (keep ? IsThere(ref m, old, were) : there) return;
            }
            else if (!keep)
            {
                // Nothing is there that it could lie on: it shrinks into a point.
                goes = new int2(Speck, 0);
                keep = again && way.x == Speck;
                if (!keep)
                {
                    n = old.Level;
                    var middle = float3.zero;
                    for (var k = 0; k < 4; k++) middle += Drawing(ref m, old.Of, old.Corner(k))->At * 0.25f;
                    if (Nearest(middle, out var c)) goal[0] = CornerOf(ref m, c, Down)->Buried;
                    else
                    {
                        goal[0] = old.Of->Verts[old.Corner(0)];
                        goal[0].Position = middle - math.normalizesafe(Drawing(ref m, old.Of, old.Corner(0))->Shape, new float3(0f, 1f, 0f)) * Deep;
                    }

                    for (var i = 1; i < (n + 1) * (n + 1); i++) goal[i] = goal[0];
                }
            }

            var ids = stackalloc int[25];
            for (var i = 0; i <= n; i++)
            for (var j = 0; j <= n; j++)
            {
                TerrainVertex v;
                TerrainEaseVertex e;
                if (keep)
                {
                    // It goes on just as it was going.
                    var id = were[i * (n + 1) + j];
                    v = old.Of->Verts[id];
                    e = old.Of->Eases[id];
                    v.Position += old.Of->Origin;
                    e.From.xyz += old.Of->Origin;
                }
                else
                {
                    v = goal[i * (n + 1) + j];
                    var was = Sample(old, seen, i * (float)old.Level / n, j * (float)old.Level / n);
                    e = new TerrainEaseVertex { From = new float4(was.At, Now), Look = Pack(was) };
                }

                var made = ids[i * (n + 1) + j] = m.Add();
                m.Verts[made] = v;
                m.Eases[made] = e;
            }

            Gone(ref m, old, were, p, axis, ids, n, goes, again);
        }
    }
}
