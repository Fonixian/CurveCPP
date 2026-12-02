#include "SolidCommon.hlsli"

// One thread per sample: the sample's world position on its own curve, w = its t on that curve
// (exactly 0 at the curve's first sample and 1 at its last). Camera-independent, so it is rerun only
// when the control points or the sample layout change.

cbuffer CameraData : register(b0)
{
  float4x4 VP;
  float2 WH;
  uint TotalPointCount;
  uint TotalCurveCount;
};

// One row per coordinate, one column per control point: row x = (P0.x, P1.x, P2.x, P3.x), likewise y
// and z, so P3 sits in the .w of every row. row_major so the rows sit in memory in that order, matching
// the CPU's XMFLOAT3X4 whatever the compiler's default matrix packing is.
struct Cubic
{
  row_major float3x4 P;
};

StructuredBuffer<Cubic> CurveControlPoints : register(t0); // one 3x4 per curve
StructuredBuffer<uint> SampleMap : register(t1);           // per sample: curve | SegmentHasPrev | SegmentHasNext
StructuredBuffer<uint2> CurveIndices : register(t2);       // FirstIndex, LastIndex per curve

RWStructuredBuffer<float4> SamplePositions : register(u0); // xyz world, w = t

float3 EvaluateBezier(Cubic c, float t)
{
  // Bernstein form
  float s = 1.0 - t;
  float st3 = 3.0 * s * t;
  return mul(c.P, float4(s * s * s, st3 * s, st3 * t, t * t * t));
}

// [range.x, range.y] -> [0.0, 1.0]
float SampleT(uint2 range, uint sampleIndex)
{
  return float(sampleIndex - range.x) / float(range.y - range.x);
}

[numthreads(256, 1, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID)
{
  uint sampleIndex = dispatchId.x;
  if (sampleIndex >= TotalPointCount) return;

  uint curve = SampleMap[sampleIndex] & SegmentCurveMask;
  float t = SampleT(CurveIndices[curve], sampleIndex);
  SamplePositions[sampleIndex] = float4(EvaluateBezier(CurveControlPoints[curve], t), t);
}
