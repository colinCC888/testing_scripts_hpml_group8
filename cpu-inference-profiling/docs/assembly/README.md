# Assembly evidence

The disassembly was captured on 2026-10-14 from the same native library used by the 2026-10-21 study. The full library SHA256 is unchanged:

`6c075c8eeb65255347a19edcbe9d7e73a586bb76fb3f2719328d6017067d10c5`

| Window | Address range, end exclusive |
|---|---|
| A | 0x7463dc8–0x7463e74 |
| B | 0x742f360–0x742f3cc |
| C | 0x7429c20–0x7429c84 |

These windows contain loads, packed-bit manipulation and SDOT operations. They are assembly loop windows, not whole named functions. Nearest exported symbols printed by objdump must not be treated as hidden kernel identities. Matching symbols/source are required to attribute exact functions and source lines; cycle samples may skid.
