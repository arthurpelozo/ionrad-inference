# v4.1.0 Windows crash diagnosis and safe-resume decision

Date: 8 October 2026

## Evidence

Windows Event 2004 reported virtual-memory exhaustion immediately before the
unexpected restart.  In the most recent event, individual Python workers were
using approximately 29--31 GB of committed virtual memory.  An earlier event
showed approximately 18--19 GB per worker.  The run then recorded multiple
`MemoryError` failures while attempting allocations smaller than 2 MB.

The system also recorded bug checks and Kernel-Power events.  Their timing,
together with the Resource Exhaustion Detector events and synchronized Python
`MemoryError` records, makes memory-pressure/system-thrashing the actionable
cause of the crashes.  This does not demonstrate defective RAM or exclude a
driver contribution to the bug check, but continuing the same long-lived
multi-worker pattern is unsafe.

## Cause in the execution design

The original shard runner kept each Python process alive across many Nautilus
fits.  NumPy/Nautilus allocations were not fully returned to Windows between
targets, so committed memory grew over time even when four workers initially
looked safe.

## Correction

The scientific likelihood, priors, sampler settings, seeds, stopping rules,
and output provenance are unchanged.  The recovery driver now runs one target
per spawned process and destroys that process afterward.  Three targets may
run concurrently.  This trades some startup time for bounded memory and
protects the workstation from cumulative allocator growth.

All previously successful records remain valid.  Failed `MemoryError` records
are automatically retried; no scientific failure is reclassified or deleted.

