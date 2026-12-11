//! Client-handle fields embedded in RM allocation and control parameters.
//!
//! A VF guest names RM clients in its own namespace. Before its request reaches GSP-RM in the
//! PF namespace, every client handle has to be translated: the top-level `hClient`, an object or
//! parent handle that names the client itself, and the fields listed here. Offsets follow the
//! 580.178.04 SDK structures; each parameter size matches the stock class and exported-method
//! tables (`resources.rs`, `rmapi::control_table`). The stock CPU-RM forwards these controls to
//! GSP-RM unchanged (for example `_nv058148rm` jumps to the generic forwarder), so GSP-RM resolves
//! the embedded handles in the namespace of the submitter.

use crate::rmapi::status::INVALID_PARAM_STRUCT;
use nv_rs_abi::NvStatus;

/// Where the client handles of one parameter block sit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClientFields {
    None,
    At(&'static [usize]),
    /// `count` handles at `base`, with the live count at `count_at`.
    List {
        count_at: usize,
        base: usize,
        max: usize,
    },
}

/// The client-handle fields of the allocation parameters of `class`.
pub const fn alloc_fields(class: u32) -> ClientFields {
    match class {
        // NV0080_ALLOC_PARAMETERS: hClientShare, hTargetClient.
        0x80 => ClientFields::At(&[0x04, 0x08]),
        // NV0005_ALLOC_PARAMETERS: hParentClient.
        0x05 | 0x78 | 0x79 | 0x7e => ClientFields::At(&[0x00]),
        // NV83DE_ALLOC_PARAMETERS: hDebuggerClient_Obsolete, hAppClient.
        0x83de => ClientFields::At(&[0x00, 0x04]),
        // NVB2CC_ALLOC_PARAMETERS: hClientTarget.
        0xb2cc => ClientFields::At(&[0x00]),
        // NV_UVM_CHANNEL_RETAINER_ALLOC_PARAMS: hClient.
        0xc574 => ClientFields::At(&[0x00]),
        _ => ClientFields::None,
    }
}

/// The client-handle fields of the parameters of control `cmd`.
pub const fn control_fields(cmd: u32) -> ClientFields {
    match cmd {
        // NV2080_CTRL_GPU_{INITIALIZE,PROMOTE,EVICT}_CTX_PARAMS: hClient, hChanClient.
        0x2080_012a..=0x2080_012c => ClientFields::At(&[0x04, 0x0c]),
        // NV2080_CTRL_GPU_EXEC_REG_OPS_PARAMS, NV2080_CTRL_GPU_MIGRATABLE_OPS_PARAMS: hClientTarget.
        0x2080_0122 | 0x2080_01a6 => ClientFields::At(&[0x00]),
        // NV2080_CTRL_GR_CTXSW_ZCULL_MODE_PARAMS: hShareClient.
        0x2080_1205 => ClientFields::At(&[0x04]),
        // NV2080_CTRL_GR_CTXSW_{ZCULL,PM}_BIND_PARAMS, NV2080_CTRL_GR_GET_CTX_BUFFER_INFO_PARAMS: hClient.
        0x2080_1208 | 0x2080_1209 | 0x2080_1219 => ClientFields::At(&[0x00]),
        // NV2080_CTRL_GR_CTXSW_PREEMPTION_BIND_PARAMS: hClient after flags.
        0x2080_1211 => ClientFields::At(&[0x04]),
        // NV2080_CTRL_FIFO_DISABLE_CHANNELS_PARAMS: numChannels, hClientList[64].
        0x2080_110b => ClientFields::List {
            count_at: 0x04,
            base: 0x18,
            max: 64,
        },
        // NV2080_CTRL_FIFO_UPDATE_CHANNEL_INFO_PARAMS: hClient.
        0x2080_1116 => ClientFields::At(&[0x00]),
        _ => ClientFields::None,
    }
}

impl ClientFields {
    /// Rewrites every listed nonzero handle of `params` through `map`, or changes nothing: a list
    /// count over its bound or past the block (INVALID_PARAM_STRUCT), or a handle `map` refuses,
    /// stops the rewrite before the first write. A field past the end of a shorter block is absent.
    pub fn rewrite(
        self,
        params: &mut [u8],
        mut map: impl FnMut(u32) -> Result<u32, NvStatus>,
    ) -> Result<(), NvStatus> {
        let offsets = self.offsets(params)?;
        for off in offsets.clone() {
            let handle = read(params, off)?;
            if handle != 0 {
                map(handle)?;
            }
        }
        for off in offsets {
            let handle = read(params, off)?;
            if handle != 0 {
                params[off..off + 4].copy_from_slice(&map(handle)?.to_le_bytes());
            }
        }
        Ok(())
    }

    fn offsets(
        self,
        params: &[u8],
    ) -> Result<impl Iterator<Item = usize> + Clone + use<>, NvStatus> {
        let (listed, base, count): (&'static [usize], usize, usize) = match self {
            Self::None => (&[], 0, 0),
            Self::At(offsets) => (offsets, 0, 0),
            Self::List {
                count_at,
                base,
                max,
            } => {
                let count = read(params, count_at).map_or(0, |count| count as usize);
                if count > max || (count != 0 && base + 4 * count > params.len()) {
                    return Err(INVALID_PARAM_STRUCT);
                }
                (&[], base, count)
            }
        };
        let len = params.len();
        Ok(listed
            .iter()
            .copied()
            .filter(move |off| off + 4 <= len)
            .chain((0..count).map(move |i| base + 4 * i)))
    }
}

fn read(params: &[u8], off: usize) -> Result<u32, NvStatus> {
    let field = params.get(off..off + 4).ok_or(INVALID_PARAM_STRUCT)?;
    Ok(u32::from_le_bytes([field[0], field[1], field[2], field[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(p: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(p[off..off + 4].try_into().unwrap())
    }

    #[test]
    fn rewrites_only_listed_nonzero_handles() {
        let mut p = [0u8; 56];
        p[4..8].copy_from_slice(&7u32.to_le_bytes());
        p[0x0c..0x10].copy_from_slice(&7u32.to_le_bytes());
        assert_eq!(alloc_fields(0x80).rewrite(&mut p, |h| Ok(h + 100)), Ok(()));
        assert_eq!((word(&p, 4), word(&p, 8), word(&p, 0x0c)), (107, 0, 7));
    }

    #[test]
    fn list_follows_its_count_and_rejects_overflow() {
        let mut p = [0u8; 536];
        p[4..8].copy_from_slice(&2u32.to_le_bytes());
        for i in 0..3 {
            p[0x18 + 4 * i..0x1c + 4 * i].copy_from_slice(&5u32.to_le_bytes());
        }
        assert_eq!(
            control_fields(0x2080_110b).rewrite(&mut p, |_| Ok(9)),
            Ok(())
        );
        assert_eq!((word(&p, 0x18), word(&p, 0x1c), word(&p, 0x20)), (9, 9, 5));
        p[4..8].copy_from_slice(&65u32.to_le_bytes());
        assert_eq!(
            control_fields(0x2080_110b).rewrite(&mut p, |_| Ok(9)),
            Err(INVALID_PARAM_STRUCT)
        );
    }

    #[test]
    fn short_blocks_and_mapping_errors_change_nothing_they_lack() {
        let mut list = [0u8; 0x18];
        list[4] = 1;
        assert_eq!(
            control_fields(0x2080_110b).rewrite(&mut list, Ok),
            Err(INVALID_PARAM_STRUCT)
        );
        let mut short = [1u8, 0, 0, 0];
        assert_eq!(
            alloc_fields(0x83de).rewrite(&mut short, |h| Ok(h + 1)),
            Ok(())
        );
        assert_eq!(short, [2, 0, 0, 0]);
        let mut p = [0u8; 12];
        p[0] = 1;
        p[4] = 2;
        assert_eq!(
            alloc_fields(0x83de).rewrite(&mut p, |h| if h == 1 {
                Ok(5)
            } else {
                Err(NvStatus(0x23))
            }),
            Err(NvStatus(0x23))
        );
        assert_eq!((word(&p, 0), word(&p, 4)), (1, 2));
        assert_eq!(control_fields(0x2080_0001), ClientFields::None);
    }
}
