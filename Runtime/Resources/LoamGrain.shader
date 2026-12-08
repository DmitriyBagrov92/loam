// Loam — grains of ground in motion (GranularSolver), drawn as instances: one lumpy mesh, a StructuredBuffer of
// GrainInstance (position, scale, rotation, material, how far it has gone into the ground). Each grain is stretched a
// little differently (from its seed), coloured by its material (the palette, _LoamColours) and flattened along the
// ground's normal as it goes into the ground. Lit by the sun (with shadows) and a three-colour sky set by GrainView —
// procedural draws get no per-object light probes.
Shader "Loam/Grain"
{
    SubShader
    {
        Tags { "RenderType" = "Opaque" "RenderPipeline" = "UniversalPipeline" "Queue" = "Geometry" }

        HLSLINCLUDE
        #pragma target 4.5
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

        struct GrainInstance
        {
            float3 position;
            float scale;
            uint2 rotation; // quaternion as 4 halves
            uint packed;    // material 6 | look 2 | wet 8 | seed 8 | variant 7 | coated 1
            uint melt;      // melted 8 | ground normal, octahedral 12 + 12
        };

        StructuredBuffer<GrainInstance> _Grains;
        StructuredBuffer<uint> _GrainClumps; // the clump each grain is stuck in (0 = none), when clumps are tinted
        half4 _LoamColours[8];
        half4 _LoamCoatColour; // what a coated grain is coated with (GrainView.CoatColour); a = how much of the grain it hides
        half3 _LoamSky, _LoamEquator, _LoamGround;
        float _LoamTintClumps;

        float3 GrainRotate(float4 q, float3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

        float4 GrainQuaternion(GrainInstance g)
        {
            return normalize(float4(f16tof32(g.rotation.x & 0xFFFF), f16tof32(g.rotation.x >> 16), f16tof32(g.rotation.y & 0xFFFF), f16tof32(g.rotation.y >> 16)));
        }

        float3 GrainGround(uint melt)
        {
            float2 f = float2((melt >> 8) & 4095u, (melt >> 20) & 4095u) / 4095.0 * 2.0 - 1.0;
            float3 n = float3(f.x, 1.0 - abs(f.x) - abs(f.y), f.y);
            float t = saturate(-n.y);
            n.x += n.x >= 0.0 ? -t : t;
            n.z += n.z >= 0.0 ? -t : t;
            return normalize(n);
        }

        // World position and normal of a vertex of the grain mesh.
        void GrainVertex(GrainInstance g, float3 positionOS, float3 normalOS, out float3 positionWS, out float3 normalWS)
        {
            uint seed = (g.packed >> 16) & 255u;
            // No two clods alike: each is stretched a little along its own axes.
            float3 stretch = 0.78 + 0.44 * float3(frac(seed * 0.618034), frac(seed * 0.754878 + 0.31), frac(seed * 0.569840 + 0.67));
            float4 q = GrainQuaternion(g);
            float3 local = GrainRotate(q, positionOS * stretch) * g.scale;
            float3 n = normalize(GrainRotate(q, normalOS / stretch));
            float melted = (g.melt & 255u) / 255.0;
            if (melted > 0.0)
            {
                // Going into the ground: flat along the ground's normal, a little wider across it.
                float3 up = GrainGround(g.melt);
                float along = dot(local, up);
                local = (local - up * along) * (1.0 + 0.2 * melted) + up * along * (1.0 - 0.9 * melted);
                n = normalize(lerp(n, up, melted * 0.85));
            }

            positionWS = g.position + local;
            normalWS = n;
        }

        half3 GrainColour(GrainInstance g, uint instance)
        {
            half3 c = _LoamColours[min(g.packed & 63u, 7u)].rgb * 1.06; // loose ground is a little paler than the bank it came from
            half wet = ((g.packed >> 8) & 255u) / 255.0;
            c *= lerp(1.0, 0.62, wet);
            // Coated (GranularSolver.Coat): the coat's colour, the grain's own light and dark a little through it.
            if ((g.packed >> 31) != 0u) c = lerp(c, _LoamCoatColour.rgb * (0.85 + 0.3 * frac(((g.packed >> 16) & 255u) * 0.618034)), _LoamCoatColour.a);
            if (_LoamTintClumps > 0.5)
            {
                uint clump = _GrainClumps[instance];
                if (clump != 0u)
                {
                    // Each clump in its own bright colour: who is stuck to whom.
                    half3 tint = 0.5 + 0.5 * cos(6.2831853 * (frac(clump * 0.381966) + half3(0.0, 0.33, 0.67)));
                    c = lerp(c, tint, 0.7);
                }
                else c *= 0.8;
            }

            return c;
        }
        ENDHLSL

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode" = "UniversalForward" }

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #pragma multi_compile_fog
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 positionWS : TEXCOORD0;
                float3 normalWS : TEXCOORD1;
                half3 colour : TEXCOORD2;
                half fogFactor : TEXCOORD3;
            };

            Varyings Vert(float3 positionOS : POSITION, float3 normalOS : NORMAL, uint instance : SV_InstanceID)
            {
                Varyings o;
                GrainInstance g = _Grains[instance];
                GrainVertex(g, positionOS, normalOS, o.positionWS, o.normalWS);
                o.positionCS = TransformWorldToHClip(o.positionWS);
                o.colour = GrainColour(g, instance);
                o.fogFactor = ComputeFogFactor(o.positionCS.z);
                return o;
            }

            half4 Frag(Varyings input) : SV_Target
            {
                float3 n = normalize(input.normalWS);
                Light sun = GetMainLight(TransformWorldToShadowCoord(input.positionWS));
                half3 sky = n.y >= 0.0 ? lerp(_LoamEquator, _LoamSky, n.y) : lerp(_LoamEquator, _LoamGround, -n.y);
                half3 light = sky + sun.color * (sun.shadowAttenuation * sun.distanceAttenuation * saturate(dot(n, sun.direction)));
                half3 colour = MixFog(input.colour * light, input.fogFactor);
                return half4(colour, 1.0);
            }
            ENDHLSL
        }

        Pass
        {
            Name "ShadowCaster"
            Tags { "LightMode" = "ShadowCaster" }
            ZWrite On
            ZTest LEqual
            ColorMask 0

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Shadows.hlsl"

            float3 _LightDirection;
            float3 _LightPosition;

            float4 Vert(float3 positionOS : POSITION, float3 normalOS : NORMAL, uint instance : SV_InstanceID) : SV_POSITION
            {
                float3 positionWS, normalWS;
                GrainVertex(_Grains[instance], positionOS, normalOS, positionWS, normalWS);
            #if _CASTING_PUNCTUAL_LIGHT_SHADOW
                float3 lightDir = normalize(_LightPosition - positionWS);
            #else
                float3 lightDir = _LightDirection;
            #endif
                float4 positionCS = TransformWorldToHClip(ApplyShadowBias(positionWS, normalWS, lightDir));
            #if UNITY_REVERSED_Z
                positionCS.z = min(positionCS.z, UNITY_NEAR_CLIP_VALUE);
            #else
                positionCS.z = max(positionCS.z, UNITY_NEAR_CLIP_VALUE);
            #endif
                return positionCS;
            }

            half4 Frag() : SV_Target { return 0; }
            ENDHLSL
        }

        Pass
        {
            Name "DepthOnly"
            Tags { "LightMode" = "DepthOnly" }
            ZWrite On
            ColorMask R

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag

            float4 Vert(float3 positionOS : POSITION, float3 normalOS : NORMAL, uint instance : SV_InstanceID) : SV_POSITION
            {
                float3 positionWS, normalWS;
                GrainVertex(_Grains[instance], positionOS, normalOS, positionWS, normalWS);
                return TransformWorldToHClip(positionWS);
            }

            half Frag() : SV_Target { return 0; }
            ENDHLSL
        }

        Pass
        {
            Name "DepthNormals"
            Tags { "LightMode" = "DepthNormals" }
            ZWrite On

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag

            struct V
            {
                float4 positionCS : SV_POSITION;
                float3 normalWS : TEXCOORD0;
            };

            V Vert(float3 positionOS : POSITION, float3 normalOS : NORMAL, uint instance : SV_InstanceID)
            {
                V o;
                float3 positionWS;
                GrainVertex(_Grains[instance], positionOS, normalOS, positionWS, o.normalWS);
                o.positionCS = TransformWorldToHClip(positionWS);
                return o;
            }

            half4 Frag(V input) : SV_Target { return half4(normalize(input.normalWS), 0); }
            ENDHLSL
        }
    }

    FallBack Off
}
