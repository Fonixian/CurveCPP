// Local (per-block) pass of the segmented exclusive prefix sum. Define SCAN_VALUE_TYPE, then include
// this - see SegmentedScanLocalFloat.hlsl and SegmentedScanLocalFloat2.hlsl.
#include "SegmentedScanCommon.hlsli"

// Per-thread partials of the block: the inclusive segmented scan over the threads' chunks.
groupshared SCAN_VALUE_TYPE gValue[2][SCAN_THREADS];
groupshared uint gFlag[2][SCAN_THREADS];

// Each thread scans its SCAN_ELEMENTS consecutive elements in registers, the threads' totals are scanned
// in groupshared memory, and every element then takes the carry of the threads before it.
[numthreads(SCAN_THREADS, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID)
{
  const SCAN_VALUE_TYPE zero = (SCAN_VALUE_TYPE)0;

  uint blockIndex = groupId.x;
  uint thread = groupThreadId.x;
  uint blockStart = blockIndex * GROUP_SIZE;
  uint first = blockStart + thread * SCAN_ELEMENTS;

  SCAN_VALUE_TYPE value[SCAN_ELEMENTS];
  uint flag[SCAN_ELEMENTS];

  uint topLevelBits = 0u;
  if (IsTopLevel != 0u && first < ElementCount)
  {
    topLevelBits = (Flags[first >> 5u] >> (first & 31u)) & ((1u << SCAN_ELEMENTS) - 1u);
  }

  uint k;
  [unroll]
  for (k = 0u; k < SCAN_ELEMENTS; ++k)
  {
    bool active = first + k < ElementCount;
    value[k] = active ? Values[first + k] : zero;
    flag[k] = !active ? 0u : ((IsTopLevel != 0u) ? ((topLevelBits >> k) & 1u) : Flags[first + k]);
  }

  // Inclusive segmented scan of the chunk: a begin drops everything before it.
  SCAN_VALUE_TYPE scanned[SCAN_ELEMENTS];
  uint seen[SCAN_ELEMENTS]; // a begin at or before this element, inside the chunk
  scanned[0] = value[0];
  seen[0] = flag[0];
  [unroll]
  for (k = 1u; k < SCAN_ELEMENTS; ++k)
  {
    scanned[k] = (flag[k] != 0u) ? value[k] : (scanned[k - 1u] + value[k]);
    seen[k] = seen[k - 1u] | flag[k];
  }

  uint src = 0u;
  gValue[src][thread] = scanned[SCAN_ELEMENTS - 1u];
  gFlag[src][thread] = seen[SCAN_ELEMENTS - 1u];
  GroupMemoryBarrierWithGroupSync();

  for (uint offset = 1u; offset < SCAN_THREADS; offset <<= 1u)
  {
    uint dst = 1u - src;

    SCAN_VALUE_TYPE partial = gValue[src][thread];
    uint partialFlag = gFlag[src][thread];

    if (thread >= offset)
    {
      SCAN_VALUE_TYPE leftValue = gValue[src][thread - offset];
      uint leftFlag = gFlag[src][thread - offset];

      partial = (partialFlag != 0u) ? partial : (leftValue + partial);
      partialFlag = leftFlag | partialFlag;
    }

    gValue[dst][thread] = partial;
    gFlag[dst][thread] = partialFlag;
    src = dst;

    GroupMemoryBarrierWithGroupSync();
  }

  // The carry into this chunk: everything the threads before it accumulated.
  SCAN_VALUE_TYPE carry = (thread == 0u) ? zero : gValue[src][thread - 1u];
  uint carryFlag = (thread == 0u) ? 0u : gFlag[src][thread - 1u];

  // Each element's output is the inclusive result of the element before it: the previous thread's last
  // (that is carry) for the first element, then this thread's own.
  SCAN_VALUE_TYPE previous = carry;
  [unroll]
  for (k = 0u; k < SCAN_ELEMENTS; ++k)
  {
    SCAN_VALUE_TYPE finalValue = (thread == 0u && k == 0u) ? zero : previous;
    if (IsTopLevel != 0u && flag[k] != 0u) finalValue = zero;

    if (first + k < ElementCount)
    {
      Values[first + k] = finalValue;
    }

    previous = (seen[k] != 0u) ? scanned[k] : (carry + scanned[k]);
  }

  // The thread that owns the block's first begin writes where it is: no begin in the threads before it
  // (carryFlag) and one in its own chunk.
  if (seen[SCAN_ELEMENTS - 1u] != 0u && carryFlag == 0u)
  {
    uint local = SCAN_ELEMENTS;
    [unroll]
    for (k = 0u; k < SCAN_ELEMENTS; ++k)
    {
      if (local == SCAN_ELEMENTS && flag[k] != 0u) local = k;
    }
    FirstBegin[blockIndex] = thread * SCAN_ELEMENTS + local;
  }

  if (thread == SCAN_THREADS - 1u)
  {
    // Inactive elements add zero and carry no begin, so the last thread's inclusive result is the block's.
    BlockSums[blockIndex] = gValue[src][thread];
    BlockFlags[blockIndex] = gFlag[src][thread];
    if (gFlag[src][thread] == 0u) FirstBegin[blockIndex] = GROUP_SIZE;
  }
}
