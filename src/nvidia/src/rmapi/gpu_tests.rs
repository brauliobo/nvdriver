//! Replays the record of the original's escape path on a GPU object built by its own probe
//! and attach routines (`tools/check_rmapi_binary.py`, `target/rmapi/original-rmapi-gpu.txt`)
//! against the node. Every status, reply byte, parameter byte, destruction order, peeked
//! word, class descriptor and class database record of the record must be reproduced;
//! nothing is masked. Not compared: the diagnostics column (assertion and log numbers of
//! the original). Since slice 3 the original's control cache runs in its normal mode and
//! the node's cache (`rmapi::cache`) has to give the same replies, hits included; the
//! record's `flush` and `cache` steps are the original's own invalidation and mode word.
//!
//! The original's own internal client holds handle 0xc1d00000 in the record; here that
//! handle is consumed and released before each case, so the generator is at the same index.
use super::client::UserWrites;
use super::escape::{self, Route, Target};
use super::gpu::*;
use super::node::{register_fd, Call, ControlNode, FileRole, Step};
use super::providers::class_db::{self, DisplayFuse};
use super::providers::kernel_ce::{self, CeMapping};
use super::providers::kernel_rc::Watchdog;
use super::server::Caller;
use super::status;
use super::system::Gpu;
use nv_rs_abi::{CardInfo, PciInfo};
extern crate std;
use std::{boxed::Box, string::String, vec::Vec};

type Node = ControlNode<8, 64>;

fn hex(text: &str) -> Vec<u8> {
    if text == "-" {
        return Vec::new();
    }
    (0..text.len() / 2)
        .map(|index| u8::from_str_radix(&text[2 * index..2 * index + 2], 16).unwrap())
        .collect()
}
fn number(text: &str) -> u64 {
    u64::from_str_radix(text, 16).unwrap()
}
fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn caller(file: u64, admin: bool, gpu_access: u32) -> Caller {
    Caller {
        owner: 0x1000 + file,
        pid: 0,
        admin,
        gpu_access,
        pinned: false,
    }
}

/// One escape through the node, as the OS adapter drives it.
fn escape_call(
    node: &mut Node,
    call: &Call,
    request: &[u8],
    params: &mut Vec<u8>,
) -> (i32, Vec<u8>) {
    let mut top = request.to_vec();
    let mut writes = UserWrites::default();
    let result = match node.prepare(call, &mut top) {
        Step::Finish(result) => result,
        Step::Copy { len, .. } => {
            // The oracle's user buffer is followed by zeroed slack.
            params.resize(params.len().max(len), 0);
            node.execute(call, &mut top, &mut params[..len], &mut writes)
        }
    };
    (result, top)
}

fn v100(minor: u32) -> Gpu {
    Gpu {
        card: CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: 0,
                bus: 0xb3,
                slot: 0,
                function: 0,
                vendor_id: 0x10de,
                device_id: 0x1db5,
            },
            gpu_id: 0xb300,
            interrupt_line: 0xd3,
            reg_address: 0xa900_0000,
            reg_size: 0x100_0000,
            fb_address: 0x3870_0000_0000,
            fb_size: 0x4_0000_0000,
            minor_number: minor,
            dev_name: [0; 10],
        },
        extra: 0,
        excluded: false,
        attached: None,
        facts: Some(GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1)),
        opens: 0,
    }
}

fn root(node: &mut Node, who: &Caller) -> u32 {
    let call = Call {
        caller: *who,
        escape: escape::RM_ALLOC,
        control_node: true,
    };
    let (result, top) = escape_call(node, &call, &[0u8; 0x30], &mut Vec::new());
    assert_eq!((result, word(&top, 40)), (0, 0));
    word(&top, 8)
}

fn alloc(node: &mut Node, who: &Caller, parent: u32, class: u32, params: &[u8]) -> (u32, u32) {
    let client: u32 = 0xc1d0_0000;
    let mut request = [0u8; 0x30];
    request[0..4].copy_from_slice(&client.to_le_bytes());
    request[4..8].copy_from_slice(&parent.to_le_bytes());
    request[12..16].copy_from_slice(&class.to_le_bytes());
    request[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    let call = Call {
        caller: *who,
        escape: escape::RM_ALLOC,
        control_node: true,
    };
    let (result, top) = escape_call(node, &call, &request, &mut params.to_vec());
    assert_eq!(result, 0);
    (word(&top, 40), word(&top, 8))
}

fn device_block(client: u32) -> [u8; 56] {
    let mut block = [0u8; 56];
    block[4..8].copy_from_slice(&client.to_le_bytes());
    block[48] = 2;
    block
}

#[test]
fn device_node_open_attaches_and_last_close_frees_devices() {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    let who = caller(0, false, 1);
    let client = root(&mut node, &who);
    let block = device_block(client);
    // Bound but no device node open: not attached, so no device.
    assert_eq!(
        alloc(&mut node, &who, client, CLASS_DEVICE, &block).0,
        status::INVALID_STATE.0
    );
    assert_eq!(node.gpu_open(1), Err(super::system::ENOENT));
    node.gpu_open(0).unwrap();
    node.gpu_open(0).unwrap();
    // A process without the node open is refused.
    let stranger = caller(0, true, 0);
    assert_eq!(
        alloc(&mut node, &stranger, client, CLASS_DEVICE, &block).0,
        status::INSUFFICIENT_PERMISSIONS.0
    );
    let (result, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
    assert_eq!(result, 0);
    let (result, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(result, 0);
    assert_eq!(
        alloc(&mut node, &who, subdevice, CLASS_BINARY_API, &[0; 4]).0,
        0
    );
    // A class without a constructor is still unavailable.
    assert_eq!(
        alloc(&mut node, &who, subdevice, 0xa081, &[]).0,
        status::NOT_SUPPORTED.0
    );
    assert_eq!((node.classes.len(), node.server.resource_count()), (3, 3));
    assert_eq!(node.gpu_release(0), 0);
    assert_eq!(node.classes.len(), 3);
    // Last close: the GPU is detached and its devices go, whoever owns them.
    assert_eq!(node.gpu_release(0), 1);
    assert_eq!((node.classes.len(), node.server.resource_count()), (0, 0));
    assert!(node.gpus.attached_device(0).is_none());
    assert_eq!(node.close(who.owner), 1);
}

#[test]
fn every_unavailable_command_is_exported_and_has_no_body() {
    for (command, handler, _) in UNAVAILABLE {
        let method = super::server::control_info(command).expect("exported by its class");
        assert_eq!(method.handler, handler, "{command:#x}");
        assert!(!IMPLEMENTED.contains(&command));
        assert!(!super::client::IMPLEMENTED.contains(&command));
    }
    for command in IMPLEMENTED {
        assert!(
            super::server::control_info(command).is_some(),
            "{command:#x}"
        );
    }
}

#[test]
fn register_fd_rules() {
    let fresh = FileRole::default();
    let registered = FileRole {
        registered: true,
        referenced: false,
    };
    assert_eq!(register_fd(&fresh, Some(&fresh), false), status::OK);
    assert_eq!(
        register_fd(&registered, Some(&fresh), false),
        status::INVALID_STATE
    );
    assert_eq!(register_fd(&fresh, None, false), status::INVALID_ARGUMENT);
    assert_eq!(
        register_fd(&fresh, Some(&fresh), true),
        status::INVALID_ARGUMENT
    );
    assert_eq!(
        register_fd(&fresh, Some(&registered), false),
        status::INVALID_ARGUMENT
    );
    let referenced = FileRole {
        registered: false,
        referenced: true,
    };
    assert_eq!(
        register_fd(&referenced, Some(&fresh), false),
        status::IN_USE
    );
}

/// The value the model holds for a word the record peeks.
fn peek(node: &mut Node, target: &str, offset: u64) -> u64 {
    if let Some(index) = target.strip_prefix("oce") {
        // OBJCE+0x488: the stubbed byte of logical copy engine `index`.
        assert_eq!(offset, 0x488);
        let index: u32 = index.parse().unwrap();
        return match node.gpus.facts_mut(0xb300).unwrap().ce {
            CeState::Loaded(mapping) => u64::from(mapping.stubbed() >> index & 1),
            CeState::NotLoaded => 0,
            CeState::Unknown => panic!("copy-engine state unknown"),
        };
    }
    let chipset = node.gpus.props.chipset;
    let props = node.gpus.facts_mut(0xb300).unwrap().props;
    let Watchdog {
        enable_requests,
        disable_requests,
        soft_disable_requests,
        flags,
    } = props.watchdog;
    match (target, offset) {
        ("gpu", 0x1e34) => u64::from(props.compute_reservation),
        ("gpu", 0x93f) => u64::from(props.byte_93f),
        ("cl", 0x6a) => u64::from(chipset.io_coherent),
        ("cl", 0xaa) => u64::from(chipset.bridge_vendor),
        ("cl", 0xa8) => u64::from(chipset.bridge_device),
        ("krc", 0x220) => u64::from(enable_requests as u32),
        ("krc", 0x224) => u64::from(disable_requests as u32),
        ("krc", 0x228) => u64::from(soft_disable_requests as u32),
        ("krc", 0x148) => u64::from(flags),
        other => panic!("no model for peek {other:?}"),
    }
}

fn pairs(fields: &[&str]) -> Vec<(u32, u32)> {
    fields
        .iter()
        .map(|field| {
            let (class, engine) = field.split_once(':').unwrap();
            (number(class) as u32, number(engine) as u32)
        })
        .collect()
}

fn poke(node: &mut Node, target: &str, offset: u64, value: u64) {
    if target == "cl" {
        let chipset = &mut node.gpus.props.chipset;
        match offset {
            0x6a => chipset.io_coherent = value != 0,
            0xaa => chipset.bridge_vendor = value as u16,
            0xa8 => chipset.bridge_device = value as u16,
            other => panic!("no model for chipset offset {other:#x}"),
        }
        return;
    }
    if target == "bif" {
        let atomics = &mut node.gpus.facts_mut(0xb300).unwrap().props.atomics;
        let index = ((offset - 0xbf0) / 8) as usize;
        match (offset - 0xbf0) % 8 {
            0 => atomics.records[index].0 = value as u8,
            4 => atomics.records[index].1 = value as u32,
            other => panic!("no model for OBJBIF record byte {other}"),
        }
        return;
    }
    if target == "krc" {
        let watchdog = &mut node.gpus.facts_mut(0xb300).unwrap().props.watchdog;
        match offset {
            0x220 => watchdog.enable_requests = value as i32,
            0x224 => watchdog.disable_requests = value as i32,
            0x228 => watchdog.soft_disable_requests = value as i32,
            0x148 => watchdog.flags = value as u32,
            other => panic!("no model for KernelRc offset {other:#x}"),
        }
        return;
    }
    if target == "sys" {
        let props = &mut node.gpus.props;
        let flag = value != 0;
        match offset {
            0x67 => props.memop = flag,
            0x6c => props.fabric[0] = flag,
            0x6d => props.fabric[1] = flag,
            0x6e => props.fabric[2] = flag,
            0xa4 => props.cc[0] = flag,
            0xa5 => props.cc[1] = flag,
            0xa7 => props.cc[2] = flag,
            0xa8 => props.cc[3] = flag,
            other => panic!("no model for system offset {other:#x}"),
        }
        return;
    }
    let props = &mut node.gpus.facts_mut(0xb300).unwrap().props;
    let flag = value != 0;
    match offset {
        0xe00 => props.is_virtual = flag,
        0x4de6 => props.passthru = flag,
        0x4de3 => props.simulation[0] = flag,
        0x4de4 => props.simulation[1] = flag,
        0x4de5 => props.simulation[2] = flag,
        0x90e => props.simulation[3] = flag,
        0x4de2 => props.simulation[4] = flag,
        0xd38 => props.subrevision = value as u8,
        0x541f => props.byte_541f = value as u8,
        0x1e2c => props.compute_mode_rules = value as u32,
        0x1e34 => props.compute_reservation = value as u32,
        0x93f => props.byte_93f = flag,
        offset if (0x6d66..0x6d66 + BYTE_TABLE_ENTRIES as u64).contains(&offset) => {
            props.byte_table[(offset - 0x6d66) as usize] = value as u8
        }
        other => panic!("no model for GPU offset {other:#x}"),
    }
}

#[test]
#[ignore = "needs NV_RS_RMAPI_GPU_ORACLE (target/rmapi/original-rmapi-gpu.txt)"]
fn original_gpu_object_record() {
    let path = std::env::var("NV_RS_RMAPI_GPU_ORACLE").expect("NV_RS_RMAPI_GPU_ORACLE");
    let text = std::fs::read_to_string(path).unwrap();
    let mut node = Box::new(Node::new());
    let (mut admin, mut access) = (false, 1u32);
    let mut roles = [FileRole::default(); 6];
    let (mut allocs, mut frees, mut controls, mut registers, mut peeks) = (0, 0, 0, 0, 0);
    let (mut cached, mut tables, mut stages) = (0, 0, 0);
    let mut purge_expected = 0;
    let mut case = String::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        let context = std::format!("case {case}: {line}");
        if fields[0] == "case" {
            case = fields[1].into();
            *node = Node::new();
            (admin, access) = (false, 1);
            roles = [FileRole::default(); 6];
            // The RM's internal client: consume its handle index.
            let kernel = caller(0xffff, true, 0);
            let handle = root(&mut node, &kernel);
            assert_eq!(handle, 0xc1d0_0000);
            assert_eq!(node.close(kernel.owner), 1);
            continue;
        }
        match fields[0] {
            // What the original's sweep read and wrote besides the display fuse, and the
            // engines it removed: the sizes of the class database below depend on them.
            "#" | "attach-reads" | "attach-writes" | "sweep-registers" | "sweep-writes" => {}
            // An original stage body ran (diagnostics column not compared) and wrote
            // registers the fixture did not apply; neither is state of the model.
            "stage" => stages += 1,
            "stage-writes" => {}
            "stage-reads" => {
                // What the body read from the GPU: the model takes its inputs from the
                // same registers. Only the copy-engine load reads any that a control here
                // depends on (`kernel_ce::REGISTERS`).
                if fields[1] == "kce-load" {
                    let mut words = [0u32; kernel_ce::REGISTERS.len()];
                    for (word, register) in words.iter_mut().zip(kernel_ce::REGISTERS) {
                        let prefix = std::format!("{register:x}=");
                        let field = fields[2..]
                            .iter()
                            .find(|field| field.starts_with(&prefix))
                            .unwrap_or_else(|| panic!("{context}: no read of {register:#x}"));
                        *word = number(&field[prefix.len()..]) as u32;
                    }
                    let mapping = CeMapping::from_registers(&words).expect("register words");
                    node.gpus.facts_mut(0xb300).unwrap().ce = CeState::Loaded(mapping);
                }
            }
            "engine-table" => {
                let table: Vec<(u32, u32, bool, u32)> = fields[1..]
                    .iter()
                    .map(|field| {
                        let parts: Vec<u32> =
                            field.split(':').map(|part| number(part) as u32).collect();
                        (parts[0], parts[1], parts[2] != 0, parts[3])
                    })
                    .collect();
                assert_eq!(table, kernel_ce::ENGINE_TABLE, "{context}");
                tables += 1;
            }
            "sweep-removed" => {
                // Only KernelDisplay owns class records; the model removes exactly it.
                let removed: Vec<u32> =
                    fields[1..].iter().map(|text| number(text) as u32).collect();
                let facts = node.gpus.facts_mut(0xb300).unwrap();
                let fuse = facts.display_fuse.expect("fuse registers of the case");
                assert_eq!(
                    removed.contains(&class_db::ENGINE_KERNEL_DISPLAY),
                    !fuse.display_present(),
                    "{context}"
                );
            }
            "sweep" => {
                assert_eq!(fields[1], "0", "{context}");
                node.gpus.facts_mut(0xb300).unwrap().swept = true;
                // The pass allocates the GPU's internal client: one client handle index
                // (its handle has another prefix and is not visible to user clients).
                let kernel = caller(0xfffe, true, 0);
                let handle = root(&mut node, &kernel);
                assert_eq!(
                    handle & 0xfffff,
                    number(fields[2]) as u32 & 0xfffff,
                    "{context}"
                );
            }
            "descriptors" => {
                assert_eq!(
                    pairs(&fields[1..]),
                    super::providers::class_db_gv100::DESCRIPTORS,
                    "{context}"
                );
                tables += 1;
            }
            "classdb" => {
                let stage = node.gpus.facts_mut(0xb300).unwrap().class_stage().unwrap();
                let model: Vec<(u32, u32)> = class_db::records(stage).collect();
                assert_eq!(pairs(&fields[1..]), model, "{context}");
                tables += 1;
            }
            "flush" => {
                node.cache.flush(0);
                node.cache.flush(super::cache::SYSTEM_INSTANCE);
            }
            "cache" => node.cache.mode = number(fields[1]) as u32,
            "gpu" => {
                let mut gpu = v100(0);
                gpu.facts = None;
                let pci = &mut gpu.card.pci_info;
                pci.domain = number(fields[1]) as u32;
                (pci.bus, pci.slot, pci.function) = (
                    number(fields[2]) as u8,
                    number(fields[3]) as u8,
                    number(fields[4]) as u8,
                );
                (pci.vendor_id, pci.device_id) =
                    (number(fields[5]) as u16, number(fields[6]) as u16);
                gpu.card.gpu_id = pci.domain << 16 | u32::from(pci.bus) << 8 | u32::from(pci.slot);
                assert_eq!(gpu.card.gpu_id, 0xb300, "{context}");
                node.gpus.add(gpu).unwrap();
            }
            "registers" => {
                let value = |offset: &str| {
                    let prefix = std::format!("{offset}=");
                    let field = fields[1..]
                        .iter()
                        .find(|field| field.starts_with(&prefix))
                        .unwrap();
                    number(&field[prefix.len()..]) as u32
                };
                // What the kernel side knows at probe time: PMC_BOOT_0 and the PCI ids,
                // which the original reads back through the BAR0 mirror of the config space.
                let facts = GpuFacts::new(
                    value("0"),
                    value("88000"),
                    value("8802c"),
                    value("88008") as u8,
                );
                assert!(facts.is_gv100(), "{context}");
                let mut facts = facts;
                // The two registers the attach-time fuse query of the display engines read.
                facts.display_fuse = Some(DisplayFuse {
                    jtag: value("1373a0"),
                    fuse: value("21c04"),
                });
                node.gpus.set_facts(0xb300, facts).unwrap();
            }
            "initialized" => {
                if fields[1] == "1" {
                    node.gpus.open(0).unwrap();
                } else {
                    // The property alone is cleared: existing objects stay.
                    node.gpus.release(0);
                }
            }
            "accessible" => access = number(fields[1]) as u32,
            "admin" => admin = fields[1] == "1",
            "poke" => poke(&mut node, fields[1], number(fields[2]), number(fields[4])),
            "peek" => {
                let model = peek(&mut node, fields[1], number(fields[2]));
                assert_eq!(model, number(fields[5]), "{context}");
                peeks += 1;
            }
            "purged" => assert_eq!(number(fields[1]), purge_expected, "{context}"),
            "freed" => {
                let expected: Vec<u32> = if fields[1] == "-" {
                    Vec::new()
                } else {
                    fields[1]
                        .split(',')
                        .map(|text| number(text) as u32)
                        .collect()
                };
                assert_eq!(node.classes.destroyed, expected, "{context}");
            }
            "R" => {
                let (file, descriptor, size) = (
                    number(fields[2]) as usize,
                    number(fields[3]) as usize,
                    number(fields[4]) as usize,
                );
                let returned = number(fields[6]) as u32;
                let result = match escape::route(escape::REGISTER_FD, size, fields[1] == "ctl", 0) {
                    Route::Fail(status) => status,
                    Route::Accept { target, .. } => {
                        assert_eq!(target, Target::RegisterFd);
                        // Descriptors 10..12 are the control files 0..2; 20..22 are device
                        // files and anything else is no file of the driver.
                        let named = (10..13).contains(&descriptor).then(|| descriptor - 10);
                        let result = register_fd(
                            &roles[file],
                            named.map(|index| &roles[index]),
                            named == Some(file),
                        );
                        if result == status::OK {
                            roles[file].registered = true;
                        }
                        result
                    }
                };
                assert_eq!(result.0, returned, "{context}");
                registers += 1;
            }
            "A" | "L" | "F" | "C" => {
                let who = caller(number(fields[2]), admin, access);
                let request = hex(fields[3]);
                let mut params = hex(fields[4]);
                let (returned, reply_expected, params_expected) =
                    (number(fields[6]) as u32, hex(fields[7]), hex(fields[8]));
                let call = Call {
                    caller: who,
                    escape: match fields[0] {
                        "F" => escape::RM_FREE,
                        "C" => escape::RM_CONTROL,
                        _ => escape::RM_ALLOC,
                    },
                    control_node: fields[1] == "ctl",
                };
                node.classes.destroyed.clear();
                let clients_before = node.server.client_count();
                let stored = node.cache.len();
                let (result, reply) = escape_call(&mut node, &call, &request, &mut params);
                cached += usize::from(fields[0] == "C" && node.cache.len() > stored);
                assert_eq!(result, if returned == 0 { 0 } else { -22 }, "{context}");
                assert_eq!(reply, reply_expected, "{context}");
                assert_eq!(
                    &params[..params_expected.len()],
                    &params_expected[..],
                    "{context}"
                );
                match fields[0] {
                    "F" => {
                        frees += 1;
                        purge_expected = (clients_before - node.server.client_count()) as u64;
                    }
                    "C" => controls += 1,
                    _ => allocs += 1,
                }
            }
            other => panic!("unknown record {other}"),
        }
    }
    assert!(allocs >= 430 && frees >= 250 && controls >= 300 && registers >= 10);
    assert!(peeks >= 210 && cached >= 30 && tables >= 17 && stages >= 32);
    std::println!(
        "rmapi GPU oracle: {allocs} allocations, {frees} frees, {controls} controls, \
         {registers} fd registrations, {peeks} peeked words, {tables} class and engine tables \
         compared, {stages} original stage bodies in front; {cached} replies entered the \
         control cache; nothing skipped"
    );
}

#[test]
fn rm_control_watchdog_perf_util_and_gpu_cache_info() {
    let mut node = Box::new(Node::new());
    node.gpus.add(v100(0)).unwrap();
    node.gpu_open(0).unwrap();
    let who = caller(0, false, 1);
    let client = root(&mut node, &who);
    let block = device_block(client);
    let (res, device) = alloc(&mut node, &who, client, CLASS_DEVICE, &block);
    assert_eq!(res, 0);
    let (res, subdevice) = alloc(&mut node, &who, device, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(res, 0);

    let ctrl = |node: &mut Node, cmd: u32, params: &mut Vec<u8>| -> u32 {
        let mut req = [0u8; 0x20];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        req[4..8].copy_from_slice(&subdevice.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        let ptr: u64 = if params.is_empty() { 0 } else { 0x1000 };
        req[16..24].copy_from_slice(&ptr.to_le_bytes());
        req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let (rc, top) = escape_call(node, &call, &req, params);
        assert_eq!(rc, 0);
        word(&top, 28)
    };

    // 1. CMD_RC_GET_WATCHDOG_INFO (0x20802209): default flags=0 -> out=0.
    let mut wd = std::vec![0xffu8; 4];
    assert_eq!(ctrl(&mut node, CMD_RC_GET_WATCHDOG_INFO, &mut wd), 0);
    assert_eq!(word(&wd, 0), 0);

    // 2. CMD_FB_GET_GPU_CACHE_INFO (0x20801315): L2 enabled (1), bypass disabled (0).
    let mut cache = std::vec![0xffu8; 16];
    assert_eq!(ctrl(&mut node, CMD_FB_GET_GPU_CACHE_INFO, &mut cache), 0);
    assert_eq!(word(&cache, 0), 0);
    assert_eq!(word(&cache, 4), 1);
    assert_eq!(word(&cache, 8), 0);
    assert_eq!(word(&cache, 12), 0);

    // 3. CMD_PERF_GET_UTILIZATION (0x20802069): domain 1 (GPU) & 2 (FB) OK, domain 99 NOT_SUPPORTED.
    let mut util = std::vec![0u8; 8];
    util[0..4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_UTILIZATION, &mut util), 0);
    assert_eq!(word(&util, 4), 0);

    util[0..4].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_UTILIZATION, &mut util), 0);
    assert_eq!(word(&util, 4), 0);

    util[0..4].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_UTILIZATION, &mut util),
        status::NOT_SUPPORTED.0
    );

    // 4. CMD_ECC_GET_CLIENT_EXPOSED_COUNTERS_INFO (0x20803404, _nv057612rm): 2 bytes.
    let mut ecc = std::vec![0xffu8; 2];
    assert_eq!(
        ctrl(
            &mut node,
            CMD_ECC_GET_CLIENT_EXPOSED_COUNTERS_INFO,
            &mut ecc
        ),
        0
    );
    assert_eq!(ecc, [1, 0]);

    // 5. CMD_GPU_GET_ID (0x20800142, _nv057815rm): 4-byte GPU ID.
    let mut gpu_id = std::vec![0xffu8; 4];
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_ID, &mut gpu_id), 0);
    assert_eq!(word(&gpu_id, 0), v100(0).card.gpu_id);

    // 6. CMD_GPU_GET_SUBDEVICE_MASK (0x20800118, _nv057841rm): single subdevice -> 1.
    let mut mask = std::vec![0u8; 4];
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_SUBDEVICE_MASK, &mut mask), 0);
    assert_eq!(word(&mask, 0), 1);

    // 7. CMD_GPU_GET_COMPUTE_MODE_RESERVATION_STATE (0x20800128, _nv057880rm): idle -> 1.
    let mut cmode = std::vec![0u8; 4];
    assert_eq!(
        ctrl(
            &mut node,
            CMD_GPU_GET_COMPUTE_MODE_RESERVATION_STATE,
            &mut cmode
        ),
        0
    );
    assert_eq!(word(&cmode, 0), 1);

    // 8. CMD_RC_GET_WATCHDOG_TIMEOUT (0x20802205, _nv058613rm): RC recovery enabled (1).
    let mut rc_to = std::vec![0u8; 4];
    assert_eq!(ctrl(&mut node, CMD_RC_GET_WATCHDOG_TIMEOUT, &mut rc_to), 0);
    assert_eq!(word(&rc_to, 0), 1);

    // 9. CMD_RC_DISABLE_WATCHDOG (0x2080220a) / CMD_RC_ENABLE_WATCHDOG (0x2080220b) /
    //    CMD_RC_RESET_COUNTER (0x20802207).
    let mut empty = std::vec![];
    assert_eq!(ctrl(&mut node, CMD_RC_DISABLE_WATCHDOG, &mut empty), 0);
    assert_eq!(ctrl(&mut node, CMD_RC_GET_WATCHDOG_INFO, &mut wd), 0);
    assert_eq!(word(&wd, 0), 1); // FLAG_DISABLED -> bit 0 set in GET_WATCHDOG_INFO
                                 // Enabling while disabled returns STATE_IN_USE (0x3e) until released.
    assert_eq!(
        ctrl(&mut node, CMD_RC_ENABLE_WATCHDOG, &mut empty),
        status::STATE_IN_USE.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_RC_RELEASE_WATCHDOG_REQUESTS, &mut empty),
        0
    );
    assert_eq!(ctrl(&mut node, CMD_RC_ENABLE_WATCHDOG, &mut empty), 0);
    assert_eq!(ctrl(&mut node, CMD_RC_RESET_COUNTER, &mut empty), 0);

    // 10. CMD_GPU_QUERY_SW_STATE_PERSISTENCE (0x800288, _nv022215rm) &
    //     CMD_GPU_MODIFY_SW_STATE_PERSISTENCE (0x800287, _nv022214rm) on Device handle.
    let dev_ctrl = |node: &mut Node, cmd: u32, params: &mut Vec<u8>| -> u32 {
        let mut req = [0u8; 0x20];
        req[0..4].copy_from_slice(&client.to_le_bytes());
        req[4..8].copy_from_slice(&device.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        let ptr: u64 = if params.is_empty() { 0 } else { 0x1000 };
        req[16..24].copy_from_slice(&ptr.to_le_bytes());
        req[24..28].copy_from_slice(&(params.len() as u32).to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let (rc, top) = escape_call(node, &call, &req, params);
        assert_eq!(rc, 0);
        word(&top, 28)
    };
    let mut persist = std::vec![0xffu8; 4];
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_QUERY_SW_STATE_PERSISTENCE, &mut persist),
        0
    );
    assert_eq!(word(&persist, 0), 1); // disabled by default
    persist.copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_MODIFY_SW_STATE_PERSISTENCE, &mut persist),
        0
    );
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_QUERY_SW_STATE_PERSISTENCE, &mut persist),
        0
    );
    assert_eq!(word(&persist, 0), 0); // enabled
    persist.copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_MODIFY_SW_STATE_PERSISTENCE, &mut persist),
        status::INVALID_ARGUMENT.0
    );

    // 11. CMD_GPU_SET_COMPUTE_PROHIBITED (0x20800143, _nv057903rm) &
    //     CMD_GPU_GET_COMPUTE_PROHIBITED (0x20800144, _nv057811rm).
    let mut cproh = std::vec![0u8; 4];
    assert_eq!(
        ctrl(&mut node, CMD_GPU_GET_COMPUTE_PROHIBITED, &mut cproh),
        0
    );
    assert_eq!(word(&cproh, 0), 2); // disabled by default
    cproh.copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GPU_SET_COMPUTE_PROHIBITED, &mut cproh),
        0
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_GET_COMPUTE_PROHIBITED, &mut cproh),
        0
    );
    assert_eq!(word(&cproh, 0), 1); // enabled
    cproh.copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GPU_SET_COMPUTE_PROHIBITED, &mut cproh),
        0
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_GET_COMPUTE_PROHIBITED, &mut cproh),
        0
    );
    assert_eq!(word(&cproh, 0), 2); // disabled again
    cproh.copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GPU_SET_COMPUTE_PROHIBITED, &mut cproh),
        status::INVALID_ARGUMENT.0
    );

    // 12. CMD_GPU_GET_FERMI_GPC_INFO (0x20800137, _nv057803rm) &
    //     CMD_GPU_GET_FERMI_TPC_INFO (0x20800138, _nv057805rm).
    let mut gpc_info = std::vec![0u8; 4];
    assert_eq!(
        ctrl(&mut node, CMD_GPU_GET_FERMI_GPC_INFO, &mut gpc_info),
        status::NOT_SUPPORTED.0
    );
    let mut tpc_info = std::vec![0u8; 8];
    assert_eq!(
        ctrl(&mut node, CMD_GPU_GET_FERMI_TPC_INFO, &mut tpc_info),
        status::NOT_SUPPORTED.0
    );

    // 13. CMD_SET_COMPUTE_MODE_RULES (0x20800130, _nv057895rm) -> QUERY (0x20800131),
    //     CMD_GPU_QUERY_GCX_PRESENT (0x2080013c, _nv057856rm),
    //     CMD_GPU_SET_FB_422 (0x2080014c, _nv057905rm).
    let mut set_rules = std::vec![0u8; 8];
    set_rules[0..4].copy_from_slice(&3u32.to_le_bytes()); // EXCLUSIVE_PROCESS
    assert_eq!(
        ctrl(&mut node, CMD_SET_COMPUTE_MODE_RULES, &mut set_rules),
        0
    );
    let mut q_rules = std::vec![0u8; 4];
    assert_eq!(
        ctrl(&mut node, CMD_QUERY_COMPUTE_MODE_RULES, &mut q_rules),
        0
    );
    assert_eq!(word(&q_rules, 0), 3);
    set_rules[0..4].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_SET_COMPUTE_MODE_RULES, &mut set_rules),
        status::INVALID_ARGUMENT.0
    );
    let mut gcx_q = std::vec![0u8; 4];
    assert_eq!(ctrl(&mut node, CMD_GPU_QUERY_GCX_PRESENT, &mut gcx_q), 0);
    let mut fb422 = std::vec![1u8; 1];
    assert_eq!(ctrl(&mut node, CMD_GPU_SET_FB_422, &mut fb422), 0);

    // 14. Device controls 0x800281 (_nv022212rm), 0x800282 (_nv022216rm),
    //     0x800283 (_nv022204rm), 0x800285 (_nv022220rm).
    let mut submasks = std::vec![0xffu8; 36];
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_GET_SUBDEVICE_MASKS, &mut submasks),
        0
    );
    assert_eq!(word(&submasks, 0), 1);
    assert_eq!(word(&submasks, 4), 1);
    assert_eq!(word(&submasks, 8), 0);
    let mut disp_owner = std::vec![0xffu8; 4];
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_GET_DISPLAY_OWNER, &mut disp_owner),
        0
    );
    assert_eq!(word(&disp_owner, 0), 0);
    disp_owner.copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_SET_DISPLAY_OWNER, &mut disp_owner),
        status::INVALID_ARGUMENT.0
    );
    disp_owner.copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_SET_DISPLAY_OWNER, &mut disp_owner),
        status::INVALID_STATE.0
    );
    assert_eq!(
        dev_ctrl(&mut node, CMD_GPU_SET_VIDLINK, &mut disp_owner),
        status::INVALID_STATE.0
    );

    // 15. Controls 0x801308, 0x20801341, 0x20801706, 0x20801707, 0x2080170c, 0x2080182c (100th control).
    let mut zbc = std::vec![0u8; 4];
    zbc.copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(dev_ctrl(&mut node, CMD_FB_SET_ZBC_REFERENCED, &mut zbc), 0);
    zbc.copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        dev_ctrl(&mut node, CMD_FB_SET_ZBC_REFERENCED, &mut zbc),
        status::INVALID_ARGUMENT.0
    );
    let mut b1 = std::vec![1u8; 1];
    assert_eq!(ctrl(&mut node, CMD_FB_SET_MEMSYS_8C49, &mut b1), 0);
    assert_eq!(ctrl(&mut node, CMD_MC_SET_GMMU_200, &mut b1), 0);
    assert_eq!(
        ctrl(&mut node, CMD_BUS_SET_KBIF_PCIE_GEN, &mut b1),
        status::NOT_SUPPORTED.0
    );
    let mut pg_q = std::vec![0u8; 16];
    assert_eq!(
        ctrl(&mut node, CMD_MC_QUERY_POWERGATING_PARAMETER, &mut pg_q),
        status::NOT_SUPPORTED.0
    );
    let mut pg_s = std::vec![0u8; 24];
    assert_eq!(
        ctrl(&mut node, CMD_MC_SET_POWERGATING_PARAMETER, &mut pg_s),
        status::NOT_SUPPORTED.0
    );

    // 16. Controls 0x20800189, 0x20800183, 0x20800190, 0x20800192, 0x2080206e,
    //     0x2080a005, 0x2080a006, 0x2080a00e, 0x2080a00f (109 implemented controls).
    let mut fab = std::vec![0xffu8; 4];
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_FABRIC_STATE, &mut fab), 0);
    assert_eq!(word(&fab, 0), 0);
    assert_eq!(
        ctrl(&mut node, CMD_GPU_SET_MIG_MODE, &mut fab),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_SET_VGPU_BAR1_P2P, &mut b1),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_SET_VGPU_BAR1_MODE, &mut fab),
        status::INVALID_STATE.0
    );
    let mut pdec = std::vec![0u8; 12];
    pdec[0..4].copy_from_slice(&4u32.to_le_bytes());
    pdec[4..8].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_PERF_DECREASE_INFO, &mut pdec),
        0
    );
    assert_eq!(word(&pdec, 4), 0);
    pdec[0..4].copy_from_slice(&5u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_PERF_DECREASE_INFO, &mut pdec),
        status::INVALID_ARGUMENT.0
    );
    let mut act = std::vec![0xffu8; 8];
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_ACTIVE_CLOCKING, &mut act), 0);
    assert_eq!(word(&act, 0), 0);
    assert_eq!(word(&act, 4), 1);
    act[0..4].copy_from_slice(&0u32.to_le_bytes());
    act[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_SET_ACTIVE_CLOCKING, &mut act), 0);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_ACTIVE_CLOCKING, &mut act), 0);
    assert_eq!(word(&act, 4), 2);
    act[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_SET_ACTIVE_CLOCKING, &mut act), 0);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_ACTIVE_CLOCKING, &mut act), 0);
    assert_eq!(word(&act, 4), 1);
    act[4..8].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_ACTIVE_CLOCKING, &mut act),
        status::INVALID_ARGUMENT.0
    );
    let mut aux = std::vec![0xffu8; 8];
    aux[0..4].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_AUX_POWER_STATE, &mut aux),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(aux[4], 0);
    let mut aux_get = std::vec![0xffu8; 8];
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_AUX_POWER_STATE, &mut aux_get),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(word(&aux_get, 0), 0);
    assert_eq!(aux_get[5], 0);

    // 17. Controls 0x20801234, 0x20801237, 0x20800139, 0x2080300c, 0x2080300e, 0x20803023, 0x2080303a (116 controls).
    let mut zc = std::vec![0u8; 8];
    assert_eq!(ctrl(&mut node, CMD_GR_ZCULL_MASK, &mut zc), 0);
    assert_eq!(word(&zc, 4), 0x7f);
    zc[0..4].copy_from_slice(&6u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GR_ZCULL_MASK, &mut zc),
        status::INVALID_ARGUMENT.0
    );
    let mut pes = std::vec![0u8; 8];
    assert_eq!(ctrl(&mut node, CMD_GR_PES_MASK, &mut pes), 0);
    assert_eq!(word(&pes, 4), 0x7);
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_FERMI_ZCULL_INFO, &mut pes), 0);
    assert_eq!(word(&pes, 4), 0x7);
    pes[0..4].copy_from_slice(&6u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GR_PES_MASK, &mut pes),
        status::INVALID_ARGUMENT.0
    );
    let mut nvl = std::vec![0u8; 8];
    assert_eq!(ctrl(&mut node, CMD_NVLINK_SET_LINK_POWER, &mut nvl), 0);
    nvl[4..8].copy_from_slice(&0x55u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_NVLINK_GET_LINK_POWER, &mut nvl), 0);
    assert_eq!(word(&nvl, 4), 0);
    nvl[4] = 6;
    assert_eq!(ctrl(&mut node, CMD_NVLINK_SET_POWER_STATE, &mut nvl), 0);
    nvl[4] = 7;
    assert_eq!(
        ctrl(&mut node, CMD_NVLINK_SET_POWER_STATE, &mut nvl),
        status::NOT_SUPPORTED.0
    );
    nvl[0..4].copy_from_slice(&6u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_NVLINK_GET_LINK_POWER, &mut nvl),
        status::INVALID_ARGUMENT.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_NVLINK_SYNC_LINKS, &mut std::vec::Vec::new()),
        0
    );

    // 18. Controls 0x20802211, 0x20808163, 0x20808164, 0x20808165, 0x80028e, 0x800290, 0x800298 (123 controls).
    let mut rc_hist = std::vec![0u8; 8];
    rc_hist[0..4].copy_from_slice(&1u32.to_le_bytes());
    rc_hist[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_RC_SET_CLEAN_ERROR_HISTORY, &mut rc_hist),
        0
    );
    rc_hist[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_RC_SET_CLEAN_ERROR_HISTORY, &mut rc_hist),
        status::INVALID_ARGUMENT.0
    );
    let mut rlock = std::vec![0u8; 4];
    rlock.copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GPU_ACQUIRE_RESOURCE_LOCK, &mut rlock),
        0
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_ACQUIRE_RESOURCE_LOCK, &mut rlock),
        0x69
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_RELEASE_RESOURCE_LOCK, &mut rlock),
        0
    );
    assert_eq!(
        ctrl(&mut node, CMD_GPU_ACQUIRE_RESOURCE_LOCK, &mut rlock),
        0
    );
    rlock.copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_GPU_ACQUIRE_RESOURCE_LOCK, &mut rlock),
        status::INVALID_ARGUMENT.0
    );
    let mut b_6d65 = std::vec![0xffu8; 1];
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_BYTE_6D65, &mut b_6d65), 0);
    assert_eq!(b_6d65[0], 0);
    let mut b_541d = std::vec![0xffu8; 1];
    assert_eq!(dev_ctrl(&mut node, CMD_GPU_GET_BYTE_541D, &mut b_541d), 0);
    assert_eq!(b_541d[0], 0);
    assert_eq!(
        dev_ctrl(
            &mut node,
            CMD_GPU_SYNC_DISPLAY_OWNER,
            &mut std::vec::Vec::new()
        ),
        0
    );
    let mut b_96a = std::vec![0xffu8; 8];
    assert_eq!(dev_ctrl(&mut node, CMD_GPU_GET_BYTE_96A, &mut b_96a), 0);
    assert_eq!(b_96a[0], 0);

    // 19. Controls 0x208081ea, 0x20800167, 0x208001b2, 0x208001e4, 0x20801817, 0x20803086, 0x20803087, 0x2080a02a (131 controls).
    let mut vbm = std::vec![0u8; 4];
    assert_eq!(
        ctrl(&mut node, CMD_GPU_GET_VIRT_BAREMETAL_MODE, &mut vbm),
        0
    );
    assert_eq!(word(&vbm, 0), 1);
    assert_eq!(
        ctrl(&mut node, CMD_GPU_NOOP_0167, &mut std::vec::Vec::new()),
        0
    );
    let mut q_b2 = std::vec![0u8; 4];
    assert_eq!(ctrl(&mut node, CMD_GPU_QUERY_STATE_01B2, &mut q_b2), 0xf);
    let mut u_e4 = std::vec![0u8; 1];
    assert_eq!(
        ctrl(&mut node, CMD_GPU_UNSUPPORTED_01E4, &mut u_e4),
        status::NOT_SUPPORTED.0
    );
    let mut bif_f = std::vec![0xffu8; 12];
    assert_eq!(
        ctrl(&mut node, CMD_BUS_GET_BIF_CHIPSET_FLAGS, &mut bif_f),
        0
    );
    assert_eq!((bif_f[0], bif_f[1]), (0, 0));
    let mut nvl_mig = std::vec![0u8; 1];
    assert_eq!(
        ctrl(&mut node, CMD_NVLINK_SET_MIG_FABRIC, &mut nvl_mig),
        status::NOT_SUPPORTED.0
    );
    let mut nvl_1660 = std::vec![0xffu8; 1];
    assert_eq!(ctrl(&mut node, CMD_NVLINK_GET_BYTE_1660, &mut nvl_1660), 0);
    assert_eq!(nvl_1660[0], 0);
    let mut perf_88221 = std::vec![0xffu8; 1];
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_BYTE_88221, &mut perf_88221), 0);
    assert_eq!(perf_88221[0], 0);

    // 20. Controls 0x20802212, 0x20809065, 0x2080a02b, 0x2080a02f, 0x2080a030, 0x2080a03a, 0x2080a06c (138 controls).
    let mut rc_get = std::vec![0u8; 8];
    assert_eq!(
        ctrl(&mut node, CMD_RC_GET_CLEAN_ERROR_HISTORY, &mut rc_get),
        0
    );
    assert_eq!((word(&rc_get, 0), word(&rc_get, 4)), (1, 1));
    let mut clk65 = std::vec![0u8; 4];
    assert_eq!(
        ctrl(&mut node, CMD_CLK_SET_PUBLIC_DOMAIN_65, &mut clk65),
        status::INVALID_ARGUMENT.0
    );
    clk65.copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_CLK_SET_PUBLIC_DOMAIN_65, &mut clk65), 0);
    let mut b1 = std::vec![0xffu8; 1];
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_BYTE_88222, &mut b1), 0);
    assert_eq!(b1[0], 0);
    b1[0] = 0xff;
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_BYTE_353, &mut b1), 0);
    assert_eq!(b1[0], 0);
    let mut f337 = std::vec![0xffu8; 4];
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_FLAG_337, &mut f337), 0);
    assert_eq!(word(&f337, 0), 0);
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_BYTE_88223, &mut b1),
        status::NOT_SUPPORTED.0
    );
    b1[0] = 0xff;
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_BYTE_8DA2C, &mut b1), 0);
    assert_eq!(b1[0], 0);

    // 21. Controls 0x20803092, 0x20809038/9039, 0x2080a053/a054/a05e/a063/a06e/a06f/a074/a085/a08c (150 controls).
    b1[0] = 1;
    assert_eq!(ctrl(&mut node, CMD_NVLINK_SET_BYTE_30678, &mut b1), 0);
    let mut w4 = std::vec![0u8; 4];
    assert_eq!(
        ctrl(&mut node, CMD_CLK_GET_FLAG_7F6, &mut w4),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_CLK_SET_FLAG_7F6, &mut w4),
        status::NOT_SUPPORTED.0
    );
    let mut w8 = std::vec![0xffu8; 8];
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_FLAG_340, &mut w8),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_FLAG_33B, &mut w8), 0);
    assert_eq!(word(&w8, 4), 1);
    w8.fill(0xff);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_COUNTERS_88210, &mut w8), 0);
    assert_eq!((word(&w8, 0), word(&w8, 4)), (0, 0));
    w8.fill(0xff);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_WORD_1B70, &mut w8), 0);
    assert_eq!((word(&w8, 0), word(&w8, 4)), (0, 0));
    b1[0] = 0xff;
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_BYTE_378, &mut b1), 0);
    assert_eq!(b1[0], 0);
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_FLAG_378, &mut w4),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_FLAG_881F0, &mut b1),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_BYTE_8F208, &mut b1),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_PERF_QUERY_357, &mut w4),
        status::NOT_SUPPORTED.0
    );
    // 22. Controls 0x2080a031 (stateful paired with 0x2080a030) and 0x20803041 (152 controls).
    let mut s337 = std::vec![0u8; 8];
    s337[0..4].copy_from_slice(&0x1234_0000u32.to_le_bytes());
    s337[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_FLAG_337, &mut s337),
        status::INVALID_ARGUMENT.0
    );
    s337[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_SET_FLAG_337, &mut s337), 0);
    assert_eq!(word(&s337, 0), 0x1234_0000);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_FLAG_337, &mut f337), 0);
    assert_eq!(word(&f337, 0), 1);
    s337[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_SET_FLAG_337, &mut s337), 0);
    assert_eq!(word(&s337, 0), 0x1234_0001);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_FLAG_337, &mut f337), 0);
    assert_eq!(word(&f337, 0), 0);
    assert_eq!(
        ctrl(&mut node, CMD_NVLINK_GET_BYTE_30540, &mut w8),
        status::NOT_SUPPORTED.0
    );
    // 23. Controls 0x2080a08d/a08e/a0a0/a0ba/a0bb/a0f4 (158 controls).
    assert_eq!(
        ctrl(&mut node, CMD_PERF_SET_357, &mut w8),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_357_BYTE, &mut b1),
        status::NOT_SUPPORTED.0
    );
    w8.fill(0xff);
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_WORDS_1B98, &mut w8), 0);
    assert_eq!((word(&w8, 0), word(&w8, 4)), (0, 0));
    b1[0] = 0x55;
    assert_eq!(ctrl(&mut node, CMD_PERF_NOOP_A0BA, &mut b1), 0);
    assert_eq!(b1[0], 0x55);
    b1[0] = 0xff;
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_CLK_BYTE_179, &mut b1), 0);
    assert_eq!(b1[0], 0);
    let mut b6 = std::vec![0xaa; 6];
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_BYTE_88226, &mut b6),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(b6, [0x00, 0xaa, 0xff, 0x00, 0xff, 0x00]);
    assert_eq!(
        ctrl(&mut node, CMD_VGPU_UNSUPPORTED_4002, &mut w4),
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        ctrl(&mut node, CMD_VGPU_UNSUPPORTED_4008, &mut w4),
        status::NOT_SUPPORTED.0
    );
}

#[test]
fn hardware_fuse_sha1_uuid_matches_gv100_b3_silicon() {
    // Exact fuses recorded from physical Tesla V100 0000:b3:00.0 (target/trace/b3-bar0.txt)
    // and verified against stock nvidia.ko cuDeviceGetUuid inside VFIO VM.
    let uuid = compute_gpu_uuid_from_fuses(
        0x1,         // 0x2125c OPT_VENDOR_CODE
        0x19,        // 0x21260 OPT_FAB_CODE
        0x1172_1089, // 0x21264 OPT_LOT_CODE_0
        0x0,         // 0x21268 OPT_LOT_CODE_1
        0x12,        // 0x2126c OPT_WAFER_ID
        0x1fd,       // 0x21270 OPT_X_COORDINATE
        0x3,         // 0x21274 OPT_Y_COORDINATE
        0x1400_00a1, // 0x00000 PMC_BOOT_0
        0x140a_1000, // 0x00a00 PMC_BOOT_42
    );
    assert_eq!(
        uuid,
        [
            0xe0, 0x25, 0x06, 0xf1, 0x56, 0x52, 0x85, 0xf5, 0x99, 0x9e, 0x65, 0xc8, 0xe8, 0xde,
            0xe0, 0x30
        ]
    );
}

#[test]
fn nv50_p2p_alloc_and_free_matches_nv049876rm() {
    use crate::rmapi::client::UserWrites;
    use crate::rmapi::escape;
    use crate::rmapi::node::{Call, ControlNode};
    use crate::rmapi::server::Caller;
    use crate::rmapi::system::Gpu;
    use nv_rs_abi::{CardInfo, PciInfo};

    let mut node = ControlNode::<8, 64>::new();
    for (minor, bus) in [(0u32, 0x1au8), (1u32, 0x1bu8)] {
        let gpu_id = u32::from(bus) << 8;
        let card = CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: 0,
                bus,
                slot: 0,
                function: 0,
                vendor_id: 0x10de,
                device_id: 0x1db5,
            },
            gpu_id,
            interrupt_line: 0,
            reg_address: 0,
            reg_size: 0,
            fb_address: 0x100_0000_0000 + u64::from(minor) * 0x10_0000_0000,
            fb_size: 0x8_0000_0000,
            minor_number: minor,
            dev_name: [0; 10],
        };
        node.gpus
            .add(Gpu {
                card,
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0, 0xa1)),
                opens: 0,
            })
            .unwrap();
        node.gpu_open(minor).unwrap();
    }

    let call = |esc: u32| Call {
        caller: Caller {
            owner: 1,
            pid: 1,
            admin: false,
            gpu_access: 0b11,
            pinned: false,
        },
        escape: esc,
        control_node: true,
    };
    let alloc = |node: &mut ControlNode<8, 64>,
                 root: u32,
                 parent: u32,
                 new: u32,
                 class: u32,
                 params: &mut [u8]|
     -> (u32, u32) {
        let mut top = [0u8; 0x30];
        top[0..4].copy_from_slice(&root.to_le_bytes());
        top[4..8].copy_from_slice(&parent.to_le_bytes());
        top[8..12].copy_from_slice(&new.to_le_bytes());
        top[12..16].copy_from_slice(&class.to_le_bytes());
        let ptr_val: u64 = if params.is_empty() { 0 } else { 0x1000 };
        top[16..24].copy_from_slice(&ptr_val.to_le_bytes());
        let mut writes = UserWrites::default();
        assert_eq!(
            node.execute(&call(escape::RM_ALLOC), &mut top, params, &mut writes),
            0
        );
        (
            u32::from_le_bytes(top[40..44].try_into().unwrap()),
            u32::from_le_bytes(top[8..12].try_into().unwrap()),
        )
    };
    let free = |node: &mut ControlNode<8, 64>, root: u32, parent: u32, obj: u32| -> u32 {
        let mut top = [0u8; 0x10];
        top[0..4].copy_from_slice(&root.to_le_bytes());
        top[4..8].copy_from_slice(&parent.to_le_bytes());
        top[8..12].copy_from_slice(&obj.to_le_bytes());
        let mut writes = UserWrites::default();
        assert_eq!(
            node.execute(&call(escape::RM_FREE), &mut top, &mut [], &mut writes),
            0
        );
        u32::from_le_bytes(top[12..16].try_into().unwrap())
    };

    // Allocate root client, two devices, and two subdevices.
    let (st, client) = alloc(&mut node, 0, 0, 0, 0x41, &mut [0u8; 4]);
    assert_eq!(st, 0);
    let mut dev0 = [0u8; 56];
    dev0[0..4].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        alloc(&mut node, client, client, 0xd0, CLASS_DEVICE, &mut dev0).0,
        0
    );
    let mut dev1 = [0u8; 56];
    dev1[0..4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        alloc(&mut node, client, client, 0xd1, CLASS_DEVICE, &mut dev1).0,
        0
    );
    assert_eq!(
        alloc(
            &mut node,
            client,
            0xd0,
            0x50,
            CLASS_SUBDEVICE,
            &mut [0u8; 4]
        )
        .0,
        0
    );
    assert_eq!(
        alloc(
            &mut node,
            client,
            0xd1,
            0x51,
            CLASS_SUBDEVICE,
            &mut [0u8; 4]
        )
        .0,
        0
    );

    // Invalid subdevice handle -> INVALID_ARGUMENT (0x1f).
    let mut bad_sub = [0u8; 72];
    bad_sub[0..4].copy_from_slice(&0x50u32.to_le_bytes());
    bad_sub[4..8].copy_from_slice(&0x999u32.to_le_bytes());
    assert_eq!(
        alloc(&mut node, client, client, 0x5000, CLASS_P2P, &mut bad_sub).0,
        status::INVALID_ARGUMENT.0
    );

    // Non-power-of-two peerIdMask -> INVALID_ARGUMENT (0x1f).
    let mut bad_mask = [0u8; 72];
    bad_mask[0..4].copy_from_slice(&0x50u32.to_le_bytes());
    bad_mask[4..8].copy_from_slice(&0x51u32.to_le_bytes());
    bad_mask[8..12].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        alloc(&mut node, client, client, 0x5000, CLASS_P2P, &mut bad_mask).0,
        status::INVALID_ARGUMENT.0
    );

    // Valid NV50_P2P alloc across GPU 0 and GPU 1 -> OK + output words initialized.
    let mut p2p = [0u8; 72];
    p2p[0..4].copy_from_slice(&0x50u32.to_le_bytes());
    p2p[4..8].copy_from_slice(&0x51u32.to_le_bytes());
    assert_eq!(
        alloc(&mut node, client, client, 0x5001, CLASS_P2P, &mut p2p).0,
        0
    );
    assert_eq!(
        u32::from_le_bytes(p2p[40..44].try_into().unwrap()),
        u32::MAX
    );
    assert_eq!(
        u32::from_le_bytes(p2p[56..60].try_into().unwrap()),
        u32::MAX
    );

    // Duplicate pair (even reversed) on same client -> INVALID_ARGUMENT (0x1f).
    let mut rev = [0u8; 72];
    rev[0..4].copy_from_slice(&0x51u32.to_le_bytes());
    rev[4..8].copy_from_slice(&0x50u32.to_le_bytes());
    assert_eq!(
        alloc(&mut node, client, client, 0x5002, CLASS_P2P, &mut rev).0,
        status::INVALID_ARGUMENT.0
    );

    // Free and re-allocate succeeds.
    assert_eq!(free(&mut node, client, client, 0x5001), 0);
    assert_eq!(
        alloc(&mut node, client, client, 0x5002, CLASS_P2P, &mut rev).0,
        0
    );
}

#[test]
fn ce_all_caps_tracks_nvlink_active_mask() {
    let mut params = [0xa5u8; 136];
    assert_eq!(ce_all_caps(0, &mut params), status::OK);
    assert_eq!(params[0x80], 0x0f);
    assert_eq!(u16::from_le_bytes([params[0], params[1]]), 0x01e3);
    assert_eq!(u16::from_le_bytes([params[4], params[5]]), 0x03e4);
    assert_eq!(u16::from_le_bytes([params[6], params[7]]), 0x03e8);
    assert_eq!(u16::from_le_bytes([params[8], params[9]]), 0x0000);

    assert_eq!(ce_all_caps(0x3f, &mut params), status::OK);
    assert_eq!(params[0x80], 0xff);
    assert_eq!(u16::from_le_bytes([params[8], params[9]]), 0x01f2);
    assert_eq!(u16::from_le_bytes([params[14], params[15]]), 0x03f0);
}

#[test]
fn nvml_client_escapes_and_rm_controls() {
    use crate::rmapi::client;
    use crate::rmapi::system;

    let mut node = Box::new(Node::new());
    let mut gpu = v100(0);
    let gpu_id = gpu.card.gpu_id;
    let facts = gpu.facts.as_mut().unwrap();
    facts.bars = Some(PciBars {
        bar0: 0xfd00_0000,
        bar0_size: 16 << 20,
        bar1: 0x8_0000_0000,
        bar1_size: 32u64 << 30,
        bar2: 0x10_0000_0000,
        bar2_size: 32 << 20,
    });
    facts.temp_celsius = 34;
    facts.gpu_initialized = true;
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();

    // NV_ESC_WAIT_OPEN_COMPLETE (0xda) & NV_ESC_NUMA_INFO (0xd7)
    let mut wait_buf = [0xffu8; 8];
    assert_eq!(system::wait_open_complete(&mut wait_buf), 0);
    assert_eq!(wait_buf, [0u8; 8]);
    let mut numa_buf = [0u8; 0x230];
    assert_eq!(system::numa_info(0x8000_0000, &mut numa_buf), 0);
    assert_eq!(i32::from_le_bytes(numa_buf[0..4].try_into().unwrap()), -1);
    assert_eq!(
        u64::from_le_bytes(numa_buf[8..16].try_into().unwrap()),
        0x8000_0000
    );

    // Client controls 0x21b, 0x279, 0x289
    let mut pci = [0u8; 12];
    pci[0..4].copy_from_slice(&gpu_id.to_le_bytes());
    assert_eq!(client::get_pci_info(&node.gpus, &mut pci), status::OK);
    assert_eq!(
        u32::from_le_bytes(pci[4..8].try_into().unwrap()),
        gpu.card.pci_info.domain
    );
    assert_eq!(
        u16::from_le_bytes(pci[8..10].try_into().unwrap()),
        u16::from(gpu.card.pci_info.bus)
    );
    assert_eq!(
        u16::from_le_bytes(pci[10..12].try_into().unwrap()),
        u16::from(gpu.card.pci_info.slot)
    );
    let mut bad_pci = [0u8; 12];
    bad_pci[0..4].copy_from_slice(&0x9999u32.to_le_bytes());
    assert_eq!(
        client::get_pci_info(&node.gpus, &mut bad_pci),
        status::OBJECT_NOT_FOUND
    );

    let mut drain = [0xa5u8; 12];
    drain[0..4].copy_from_slice(&gpu_id.to_le_bytes());
    assert_eq!(
        client::query_drain_state(&node.gpus, &mut drain),
        status::OK
    );
    assert_eq!(&drain[4..12], &[0u8; 8]);
    assert_eq!(
        client::wait_attach_nodes(&node.gpus, &gpu_id.to_le_bytes()),
        status::OK
    );
    assert_eq!(
        client::wait_attach_nodes(&node.gpus, &0x9999u32.to_le_bytes()),
        status::INVALID_ARGUMENT
    );

    // Subdevice NVML controls
    let who = caller(0, false, 1);
    let h_client = root(&mut node, &who);
    let block = device_block(h_client);
    let (res, h_dev) = alloc(&mut node, &who, h_client, CLASS_DEVICE, &block);
    assert_eq!(res, 0);
    let (res, h_sub) = alloc(&mut node, &who, h_dev, CLASS_SUBDEVICE, &[0; 4]);
    assert_eq!(res, 0);

    let ctrl = |node: &mut Node, cmd: u32, buf: &mut [u8]| -> u32 {
        let mut req = [0u8; 0x20];
        req[0..4].copy_from_slice(&h_client.to_le_bytes());
        req[4..8].copy_from_slice(&h_sub.to_le_bytes());
        req[8..12].copy_from_slice(&cmd.to_le_bytes());
        req[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        req[24..28].copy_from_slice(&(buf.len() as u32).to_le_bytes());
        let call = Call {
            caller: who,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        let mut vec = buf.to_vec();
        let (rc, top) = escape_call(node, &call, &req, &mut vec);
        assert_eq!(rc, 0);
        buf.copy_from_slice(&vec);
        word(&top, 28)
    };

    // 0x208001b2 live GPU -> OK + 0 (NONE)
    let mut rec = [0xa5u8; 4];
    assert_eq!(ctrl(&mut node, CMD_GPU_QUERY_STATE_01B2, &mut rec), 0);
    assert_eq!(rec, [0u8; 4]);

    // 0x20800406 time correlation
    let mut tcorr = [0u8; 264];
    tcorr[0] = 3;
    tcorr[1] = 1;
    assert_eq!(
        ctrl(
            &mut node,
            CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO,
            &mut tcorr
        ),
        0
    );

    // 0x2080016d & 0x2080017b encoder / FBC stats
    let mut stats = [0xa5u8; 12];
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_ENCODER_STATS, &mut stats), 0);
    assert_eq!(stats, [0u8; 12]);
    let mut fbc = [0xa5u8; 12];
    assert_eq!(ctrl(&mut node, CMD_GPU_GET_FBC_STATS, &mut fbc), 0);
    assert_eq!(fbc, [0u8; 12]);

    // 0x20801813 & 0x20801819 PCIe error counters & throughput
    let mut perr = [0xa5u8; 76];
    assert_eq!(
        ctrl(&mut node, CMD_BUS_GET_PCIE_ERROR_COUNTERS, &mut perr),
        0
    );
    assert_eq!(&perr[4..76], &[0u8; 72]);
    let mut ptp = [0xa5u8; 32];
    assert_eq!(ctrl(&mut node, CMD_BUS_GET_PCIE_THROUGHPUT, &mut ptp), 0);
    assert_eq!(&ptp[4..32], &[0u8; 28]);

    // 0x20802087, 0x2080a080, 0x2080a097 utilization & throttle reasons
    let mut eutil = [0xa5u8; 12];
    assert_eq!(
        ctrl(&mut node, CMD_PERF_GET_ENGINE_UTILIZATION, &mut eutil),
        0
    );
    assert_eq!(u32::from_le_bytes(eutil[4..8].try_into().unwrap()), 0);
    let mut throttle = [0xa5u8; 52];
    assert_eq!(
        ctrl(
            &mut node,
            CMD_PERF_GET_CURRENT_CLOCKS_THROTTLE_REASONS,
            &mut throttle
        ),
        0
    );
    assert_eq!(u32::from_le_bytes(throttle[0..4].try_into().unwrap()), 0xff);
    assert_eq!(u32::from_le_bytes(throttle[4..8].try_into().unwrap()), 0x3f);
    assert_eq!(
        u32::from_le_bytes(throttle[8..12].try_into().unwrap()),
        0x20
    );
    assert_eq!(
        u32::from_le_bytes(throttle[12..16].try_into().unwrap()),
        0x3f
    );
    assert_eq!(
        u32::from_le_bytes(throttle[16..20].try_into().unwrap()),
        0x3f
    );
    assert_eq!(&throttle[20..52], &[0u8; 32]);
    let mut util2 = [0u8; 1168];
    util2[0..4].copy_from_slice(&2u32.to_le_bytes());
    util2[4..8].copy_from_slice(&1u32.to_le_bytes());
    util2[20..24].copy_from_slice(&0x10_0000u32.to_le_bytes());
    assert_eq!(ctrl(&mut node, CMD_PERF_GET_UTILIZATION_V2, &mut util2), 0);
    assert_eq!(
        u32::from_le_bytes(util2[0x48c..0x490].try_into().unwrap()),
        1
    );

    // 0x20800513 thermal system execute v2
    let mut therm = [0u8; 1432];
    therm[0..4].copy_from_slice(&1u32.to_le_bytes());
    therm[8..12].copy_from_slice(&0x2cu32.to_le_bytes());
    therm[20..24].copy_from_slice(&1u32.to_le_bytes());
    therm[32..36].copy_from_slice(&0x1500u32.to_le_bytes()); // GET_THERMAL_SENSOR_TEMP
    therm[36..40].copy_from_slice(&0u32.to_le_bytes()); // sensor 0
    assert_eq!(
        ctrl(&mut node, CMD_THERMAL_SYSTEM_EXECUTE_V2, &mut therm),
        0
    );
    assert_eq!(u32::from_le_bytes(therm[16..20].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(therm[40..44].try_into().unwrap()), 34);

    // 0x20801303 BAR1 + CC protected memory indices
    let mut fb = [0u8; 1028];
    fb[0..4].copy_from_slice(&3u32.to_le_bytes());
    fb[4..8].copy_from_slice(&5u32.to_le_bytes()); // BAR1_SIZE
    fb[12..16].copy_from_slice(&6u32.to_le_bytes()); // BAR1_AVAIL_SIZE
    fb[20..24].copy_from_slice(&0x30u32.to_le_bytes()); // CC protected mem
    assert_eq!(ctrl(&mut node, CMD_FB_INFO_V2, &mut fb), 0);
    assert_eq!(
        u32::from_le_bytes(fb[8..12].try_into().unwrap()),
        0x200_0000
    );
    assert_eq!(
        u32::from_le_bytes(fb[16..20].try_into().unwrap()),
        0x1ff_f800
    );
    assert_eq!(u32::from_le_bytes(fb[24..28].try_into().unwrap()), 0);
}

#[test]
fn nvml_complete_parity_controls() {
    use super::nvml_ctrl;
    use super::server::Control;

    // 1. 0x20801802 BUS_GET_INFO v1 converter (nested_plan + bus_info_v1)
    let mut top = [0u8; 0x20];
    top[8..12].copy_from_slice(&CMD_BUS_INFO.to_le_bytes());
    let mut bus_params = [0u8; 16];
    bus_params[0..4].copy_from_slice(&4u32.to_le_bytes());
    bus_params[8..16].copy_from_slice(&0x7ffe_1000u64.to_le_bytes());
    let plan = ControlNode::<4, 16>::nested_plan(&top, &bus_params).expect("bus_info nested plan");
    assert_eq!(
        (plan.input, plan.output, plan.len),
        (0x7ffe_1000, 0x7ffe_1000, 32)
    );
    let mut nested = [0u8; 32];
    nested[0..4].copy_from_slice(&0x0u32.to_le_bytes());
    nested[8..12].copy_from_slice(&0x3u32.to_le_bytes());
    nested[16..20].copy_from_slice(&0x7u32.to_le_bytes());
    nested[24..28].copy_from_slice(&0x2du32.to_le_bytes());
    assert_eq!(
        bus_info_v1(0x0000_0100, &bus_params, &mut nested),
        status::OK
    );
    assert_eq!(u32::from_le_bytes(nested[4..8].try_into().unwrap()), 3);
    assert_eq!(
        u32::from_le_bytes(nested[12..16].try_into().unwrap()),
        0x0445_4103
    );
    assert_eq!(
        u32::from_le_bytes(nested[20..24].try_into().unwrap()),
        0x1103_0100
    );
    assert_eq!(
        u32::from_le_bytes(nested[28..32].try_into().unwrap()),
        0x0022_2000
    );
    // Unknown index -> NOT_SUPPORTED (so Host Max reports N/A)
    let mut bad_nested = [0u8; 8];
    bad_nested[0..4].copy_from_slice(&0x1cu32.to_le_bytes());
    bus_params[0..4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        bus_info_v1(0x0000_0100, &bus_params, &mut bad_nested),
        status::NOT_SUPPORTED
    );

    // 2. 0x20800802 BIOS_GET_INFO v1 converter (nested_plan + bios_info_v1)
    top[8..12].copy_from_slice(&CMD_BIOS_INFO.to_le_bytes());
    let mut bios_params = [0u8; 16];
    bios_params[0..4].copy_from_slice(&2u32.to_le_bytes());
    bios_params[8..16].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
    let bplan =
        ControlNode::<4, 16>::nested_plan(&top, &bios_params).expect("bios_info nested plan");
    assert_eq!(
        (bplan.input, bplan.output, bplan.len),
        (0x7ffe_2000, 0x7ffe_2000, 16)
    );
    let mut bios_nested = [0u8; 16];
    bios_nested[0..4].copy_from_slice(&1u32.to_le_bytes());
    bios_nested[8..12].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        nvml_ctrl::bios_info_v1(&bios_params, &mut bios_nested),
        status::OK
    );
    assert_eq!(
        u32::from_le_bytes(bios_nested[4..8].try_into().unwrap()),
        0x03
    );
    assert_eq!(
        u32::from_le_bytes(bios_nested[12..16].try_into().unwrap()),
        0x8800_4300
    );

    // 3. 0x20800102 GPU_GET_INFO_V2 PDI indices 0x23/0x24
    let mut ginfo = [0u8; 564];
    ginfo[0..4].copy_from_slice(&2u32.to_le_bytes());
    ginfo[4..8].copy_from_slice(&0x23u32.to_le_bytes());
    ginfo[12..16].copy_from_slice(&0x24u32.to_le_bytes());
    assert_eq!(gpu_info_v2(&mut ginfo), status::OK);
    assert_eq!(
        u32::from_le_bytes(ginfo[8..12].try_into().unwrap()),
        0xd23f_25ce
    );
    assert_eq!(
        u32::from_le_bytes(ginfo[16..20].try_into().unwrap()),
        0xd2c3
    );

    // 4. 0x20801303 FB_GET_INFO_V2 indices 0x1d (BAR1 avail) & 0x33 (CC protected)
    let mut fb = [0u8; 1028];
    fb[0..4].copy_from_slice(&2u32.to_le_bytes());
    fb[4..8].copy_from_slice(&0x1du32.to_le_bytes());
    fb[12..16].copy_from_slice(&0x33u32.to_le_bytes());
    let bars = PciBars {
        bar0: 0,
        bar0_size: 16 << 20,
        bar1: 0,
        bar1_size: 32u64 << 30,
        bar2: 0,
        bar2_size: 32 << 20,
    };
    assert_eq!(fb_info_v2(&bars, 0, &mut fb), status::OK);
    assert_eq!(
        u32::from_le_bytes(fb[8..12].try_into().unwrap()),
        0x1ff_f800
    );
    assert_eq!(u32::from_le_bytes(fb[16..20].try_into().unwrap()), 0);

    // 4b. 0x20801303 FB_GET_INFO_V2 with explicit hardware VRAM size on 16 GiB PCIe (256 MiB BAR1)
    let mut fb16 = [0u8; 1028];
    fb16[0..4].copy_from_slice(&2u32.to_le_bytes());
    fb16[4..8].copy_from_slice(&0x8u32.to_le_bytes()); // RAM size in KiB
    fb16[12..16].copy_from_slice(&0x5u32.to_le_bytes()); // BAR1 size in KiB
    let small_bar1 = PciBars {
        bar0: 0,
        bar0_size: 16 << 20,
        bar1: 0,
        bar1_size: 256 << 20,
        bar2: 0,
        bar2_size: 32 << 20,
    };
    assert_eq!(
        fb_info_v2_with_usable(&small_bar1, 16u64 << 30, 0, &mut fb16),
        status::OK
    );
    assert_eq!(
        u32::from_le_bytes(fb16[8..12].try_into().unwrap()),
        16 * 1024 * 1024
    );
    assert_eq!(
        u32::from_le_bytes(fb16[16..20].try_into().unwrap()),
        256 * 1024
    );

    // 5. Thermal thresholds (0x20808546), policy (0x2080852a), memory channel (0x2080853a/3b)
    let mut tev = [0u8; 24];
    tev[0] = 0x16; // GPU Shutdown Temp = 90 C
    assert_eq!(nvml_ctrl::thermal_event_temp(&mut tev), status::OK);
    assert_eq!(u32::from_le_bytes(tev[4..8].try_into().unwrap()), 90 << 8);
    tev[0] = 0x0d; // GPU Slowdown Temp = 87 C
    assert_eq!(nvml_ctrl::thermal_event_temp(&mut tev), status::OK);
    assert_eq!(u32::from_le_bytes(tev[4..8].try_into().unwrap()), 87 << 8);
    tev[0] = 0x08; // unsupported
    assert_eq!(
        nvml_ctrl::thermal_event_temp(&mut tev),
        status::NOT_SUPPORTED
    );

    let mut tpol = [0u8; 1784];
    assert_eq!(nvml_ctrl::thermal_policy_info(&mut tpol), status::OK);
    assert_eq!(
        u32::from_le_bytes(tpol[0x40..0x44].try_into().unwrap()),
        83 << 8
    );
    assert_eq!(
        u32::from_le_bytes(tpol[0xac..0xb0].try_into().unwrap()),
        85 << 8
    );

    let mut tchs = [0u8; 1832];
    tchs[4..8].copy_from_slice(&0x1000_0000u32.to_le_bytes()); // channel 28 (memory)
    assert_eq!(nvml_ctrl::thermal_channel_status(31, &mut tchs), status::OK);
    assert_eq!(
        u32::from_le_bytes(tchs[0x648..0x64c].try_into().unwrap()),
        1
    );
    assert_eq!(
        u32::from_le_bytes(tchs[0x64c..0x650].try_into().unwrap()),
        31 << 8
    );

    // 6. Power limits (0x2080a618 / 0x2080a61d / 0x2080a61f) & draw (0x2080a613)
    let mut ppol = std::vec![0u8; 8620];
    assert_eq!(nvml_ctrl::pmgr_pwr_policy_info(&mut ppol), status::OK);
    assert_eq!(
        u32::from_le_bytes(ppol[0x3f0..0x3f4].try_into().unwrap()),
        150_000
    );
    assert_eq!(
        u32::from_le_bytes(ppol[0x3f4..0x3f8].try_into().unwrap()),
        300_000
    );
    let mut plim_client = [0u8; 12];
    plim_client[1] = 0xfd;
    assert_eq!(
        nvml_ctrl::pmgr_pwr_policy_limit_arb_input_get(&mut plim_client),
        status::OK
    );
    assert_eq!(
        u32::from_le_bytes(plim_client[4..8].try_into().unwrap()),
        300_000
    );
    let mut plim_short = [0u8; 8];
    assert_eq!(
        nvml_ctrl::pmgr_pwr_policy_limit_arb_input_get(&mut plim_short),
        status::INVALID_PARAM_STRUCT
    );
    let mut plim = [0u8; 8];
    assert_eq!(nvml_ctrl::pmgr_pwr_policy_limit_get(&mut plim), status::OK);
    assert_eq!(u32::from_le_bytes(plim[4..8].try_into().unwrap()), 300_000);
    let mut pstat = std::vec![0u8; 16916];
    assert_eq!(nvml_ctrl::pmgr_pwr_monitor_status(&mut pstat), status::OK);
    assert_eq!(u32::from_le_bytes(pstat[8..12].try_into().unwrap()), 39_500);

    // 7. Clocks (0x2080a0a7 / 0x2080a0a4) & Throttle (0x2080a081 / 0x2080a014)
    let mut pstates = std::vec![0u8; 14988];
    assert_eq!(nvml_ctrl::perf_pstates_info(&mut pstates), status::OK);
    assert_eq!(
        u32::from_le_bytes(pstates[0x5a8..0x5ac].try_into().unwrap()),
        1_530_000
    );
    assert_eq!(
        u32::from_le_bytes(pstates[0x5d8..0x5dc].try_into().unwrap()),
        877_000
    );
    assert_eq!(
        u32::from_le_bytes(pstates[0x634..0x638].try_into().unwrap()),
        1_372_000
    );

    let mut vpstates = std::vec![0u8; 67396];
    assert_eq!(nvml_ctrl::perf_vpstates_info(&mut vpstates), status::OK);
    assert_eq!(
        u32::from_le_bytes(vpstates[0x58..0x5c].try_into().unwrap()),
        1290
    );
    assert_eq!(
        u32::from_le_bytes(vpstates[0x68..0x6c].try_into().unwrap()),
        877
    );
    assert_eq!(
        u32::from_le_bytes(vpstates[0x160..0x164].try_into().unwrap()),
        1530
    );

    let mut dec = [0u8; 12];
    assert_eq!(
        nvml_ctrl::perf_get_perf_decrease_info_a014(&mut dec),
        status::OK
    );
    assert_eq!(u32::from_le_bytes(dec[4..8].try_into().unwrap()), 4);

    // 8. Board / Part / InfoROM (0x208001a4 / 0x2080014b)
    let mut part = [0u8; 16];
    assert_eq!(nvml_ctrl::gpu_part_number(0x1db5, &mut part), status::OK);
    assert_eq!(u32::from_le_bytes(part[0..4].try_into().unwrap()), 0x1db5);
    let mut objv = [b'E', b'C', b'C', 0, 0];
    assert_eq!(nvml_ctrl::gpu_inforom_object_version(&mut objv), status::OK);
    assert_eq!((objv[3], objv[4]), (5, 0));
    let mut pwrv = [b'P', b'W', b'R', 0, 0];
    assert_eq!(
        nvml_ctrl::gpu_inforom_object_version(&mut pwrv),
        status::OBJECT_NOT_FOUND
    );

    // 9. Accounting state (0x00000b02)
    struct OneGpu;
    impl super::client::SystemView for OneGpu {
        fn probed(&self, _: usize) -> Option<super::client::ProbedGpu> {
            None
        }
        fn attached(&self, i: usize) -> Option<super::client::AttachedGpu> {
            (i == 0).then_some(super::client::AttachedGpu {
                gpu_id: 0x0000_0100,
                gpu_instance: 0,
                device_instance: 0,
                subdevice_instance: 0,
                board_id: 0,
                numa_id: super::client::INVALID_ID,
                sli_status: 0,
                flags: super::client::IdFlags::default(),
            })
        }
        fn imex_channel_count(&self) -> u32 {
            0
        }
    }
    let _ = Control {
        client: 0,
        object: 0,
        cmd: super::client::CMD_GET_ACCOUNTING_STATE,
        flags: 0,
        params_size: 12,
        pointer_nonnull: true,
    };
    let mut acc = [0u8; 12];
    acc[0..4].copy_from_slice(&0x0000_0100u32.to_le_bytes());
    assert_eq!(
        super::client::get_accounting_state(&OneGpu, &mut acc),
        status::OK
    );
    assert_eq!(u32::from_le_bytes(acc[8..12].try_into().unwrap()), 1);
}

#[test]
fn ctrl_ext_rea_handlers_match_580_oracle() {
    use super::ctrl_ext;

    // 1. Device controls (0x0080xxxx)
    let mut bif = [0xAAu8; 12];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_BIF_GET_DMA_BASE_SYSMEM_ADDR, &mut bif),
        Some(status::OK)
    );
    assert_eq!(bif, [0u8; 12]);

    let mut vsw = [0u8; 12];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_GPU_GET_VIRTUALIZATION_SWITCH, &mut vsw),
        Some(status::NOT_SUPPORTED)
    );
    let mut aes = [0u8; 32];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_CIPHER_AES_ENCRYPT, &mut aes),
        Some(status::INVALID_DEVICE)
    );
    let mut sk = [0u8; 16];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_CIPHER_SESSION_KEY, &mut sk),
        Some(status::INVALID_DEVICE)
    );
    let mut sks = [0xAAu8; 4];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_CIPHER_SESSION_KEY_STATUS, &mut sks),
        Some(status::OK)
    );
    assert_eq!(sks, [0u8; 4]);

    let mut dma_bad = [0u8; 12];
    dma_bad[0..4].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_DMA_GET_CAPS, &mut dma_bad),
        Some(status::INVALID_ARGUMENT)
    );
    let mut dma_ok = [0xAAu8; 12];
    dma_ok[0..4].copy_from_slice(&8u32.to_le_bytes());
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_DMA_GET_CAPS, &mut dma_ok),
        Some(status::OK)
    );
    assert_eq!(&dma_ok[4..12], &[0x19, 0, 0, 0, 0, 0, 0, 0]);

    let mut vas0 = 0u32.to_le_bytes();
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_DMA_SET_DEFAULT_VASPACE, &mut vas0),
        Some(status::OK)
    );
    let mut vas1 = 1u32.to_le_bytes();
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_DEV_DMA_SET_DEFAULT_VASPACE, &mut vas1),
        Some(status::NOT_SUPPORTED)
    );

    // 2. 0x20800a55 exact u16 device-ID lookup table (0x0301, 0x0201, miss)
    let mut id1 = [0x1f, 0x46, 0, 0, 0xAA, 0xAA];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_INTERNAL_LOOKUP_DEVID_0A55, &mut id1),
        Some(status::OK)
    );
    assert_eq!(&id1[4..6], &[0x01, 0x03]);

    let mut id2 = [0x13, 0x15, 0, 0, 0xAA, 0xAA];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_INTERNAL_LOOKUP_DEVID_0A55, &mut id2),
        Some(status::OK)
    );
    assert_eq!(&id2[4..6], &[0x01, 0x02]);

    let mut id3 = [0xb5, 0x1d, 0, 0, 0xAA, 0xAA];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_INTERNAL_LOOKUP_DEVID_0A55, &mut id3),
        Some(status::OK)
    );
    assert_eq!(&id3[4..6], &[0x00, 0xAA]);

    // 3. 0x20801352 FB compression caps
    let mut fb52 = [0xAAu8; 32];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_FB_GET_COMPRESSION_CAPS_1352, &mut fb52),
        Some(status::OK)
    );
    assert_eq!(u64::from_le_bytes(fb52[0..8].try_into().unwrap()), 0x18);
    assert_eq!(u64::from_le_bytes(fb52[8..16].try_into().unwrap()), 0x10);
    assert_eq!(u64::from_le_bytes(fb52[16..24].try_into().unwrap()), 0x20);
    assert_eq!(u32::from_le_bytes(fb52[24..28].try_into().unwrap()), 0);

    // 4. 0x2080a02e perf caps (flag=0 -> 0x02, flag=1 -> b & 0xfa)
    let mut p2e = [0xffu8, 0];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_PERF_GET_CAPS_A02E, &mut p2e),
        Some(status::OK)
    );
    assert_eq!(p2e, [0x02, 0]);
    let mut p2e_b = [0xffu8, 1];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_PERF_GET_CAPS_A02E, &mut p2e_b),
        Some(status::OK)
    );
    assert_eq!(p2e_b, [0xfa, 1]);

    // 5. 0x2080e0d0 perf limit validation
    let mut e0_bad = [0u8; 8];
    e0_bad[4..8].copy_from_slice(&5u32.to_le_bytes());
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_PERF_SET_LIMIT_E0D0, &mut e0_bad),
        Some(status::INVALID_ARGUMENT)
    );
    let mut e0_ok = [0u8; 8];
    e0_ok[4..8].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_PERF_SET_LIMIT_E0D0, &mut e0_ok),
        Some(status::NOT_SUPPORTED)
    );

    // 6. 0x2080a635 pmgr query (>=6 sets word 1 to 1)
    let mut pm35 = [0u8; 28];
    pm35[0..4].copy_from_slice(&6u32.to_le_bytes());
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_PMGR_QUERY_A635, &mut pm35),
        Some(status::OK)
    );
    assert_eq!(u32::from_le_bytes(pm35[4..8].try_into().unwrap()), 1);

    // 7. 0x2080a70c lpwr counters (4 pairs, idx <= 3)
    let mut lp0c = [0xAAu8; 32];
    for i in 0..4u32 {
        lp0c[(i * 8) as usize..(i * 8 + 4) as usize].copy_from_slice(&i.to_le_bytes());
    }
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_LPWR_GET_COUNTERS_A70C, &mut lp0c),
        Some(status::OK)
    );
    for i in 0..4usize {
        assert_eq!(
            u32::from_le_bytes(lp0c[i * 8 + 4..i * 8 + 8].try_into().unwrap()),
            0
        );
    }
    lp0c[16..20].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_LPWR_GET_COUNTERS_A70C, &mut lp0c),
        Some(status::INVALID_ARGUMENT)
    );

    // 8. 0x2080e805 exact byte preservation
    let mut e805 = [0xAAu8; 24];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_MISC_GET_STATS_E805, &mut e805),
        Some(status::OK)
    );
    assert_eq!(&e805[0..16], &[0u8; 16]);
    assert_eq!(e805[16], 0xAA);
    assert_eq!(&e805[17..21], &[0u8; 4]);
    assert_eq!(&e805[21..24], &[0xAAu8; 3]);

    // 9. Zero-fill + status controls (0x20800a5c, 0x20808524, 0x2080a0b2, 0x20803047, 0x20800ada)
    let mut buf_a5c = std::vec![0xAAu8; 2112];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_INTERNAL_ZERO_UNSUP_0A5C, &mut buf_a5c),
        Some(status::NOT_SUPPORTED)
    );
    assert!(buf_a5c.iter().all(|&b| b == 0));

    let mut t8524 = [0xAAu8; 4];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_THERM_GET_ZERO_8524, &mut t8524),
        Some(status::OK)
    );
    assert_eq!(t8524, [0u8; 4]);

    let mut b_a0b2 = [0u8; 4];
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_PERF_GENERIC_A0B2, &mut b_a0b2),
        Some(status::UNKNOWN_ESCAPE)
    );
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_NVLINK_UNSUP_3047, &mut []),
        Some(status::NOT_SUPPORTED)
    );
    assert_eq!(
        ctrl_ext::dispatch(ctrl_ext::CMD_INTERNAL_GSP_GET_LOG_0ADA, &mut []),
        Some(status::INVALID_STATE)
    );
    assert_eq!(ctrl_ext::dispatch(0xDEAD_BEEF, &mut []), None);
}

#[test]
fn ctrl_ext2_rea_verified_handlers() {
    use crate::rmapi::ctrl_ext2;

    // 1. 0x20800807 BIOS SKU info: null-terminates 4x64B slots and returns INVALID_DATA (0x25)
    let mut b0807 = [0xAAu8; 256];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_BIOS_0807, &mut b0807),
        Some(status::INVALID_DATA)
    );
    assert_eq!(b0807[0], 0);
    assert_eq!(b0807[1], 0xAA);
    assert_eq!(b0807[64], 0);
    assert_eq!(b0807[128], 0);
    assert_eq!(b0807[192], 0);

    // 2. 0x20800aae & 0x20803038 NVLINK get/set state
    let mut nv0 = [0u8; 16];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_INTERNAL_0AAE, &mut nv0),
        Some(status::INVALID_STATE)
    );
    let mut nv1 = [0xAAu8; 16];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_NVLINK_3038, &mut nv1),
        Some(status::OK)
    );
    assert_eq!(&nv1[8..16], &[0xFFu8; 8]);

    // 3. 0x2080a00d & 0x2080a066 off16 validation
    let mut p0d = [0u8; 20];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A00D, &mut p0d),
        Some(status::INVALID_PARAM_STRUCT)
    );
    p0d[16..20].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A066, &mut p0d),
        Some(status::NOT_SUPPORTED)
    );

    // 4. 0x2080a028 & 0x2080a09f count validation (<= 32)
    let mut p28 = std::vec![0u8; 0x410];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A028, &mut p28),
        Some(status::OK)
    );
    p28[8..12].copy_from_slice(&33u32.to_le_bytes());
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A028, &mut p28),
        Some(status::INVALID_ARGUMENT)
    );
    let mut p9f = std::vec![0u8; 0x210];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A09F, &mut p9f),
        Some(status::NOT_SUPPORTED)
    );
    p9f[0x20c..0x210].copy_from_slice(&33u32.to_le_bytes());
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A09F, &mut p9f),
        Some(status::INVALID_ARGUMENT)
    );

    // 5. 0x2080a708 LPWR status -> 3u8, OK; 0x2080a704 -> 0u8, OK
    let mut lp08 = [0xAAu8; 1];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_LPWR_A7_A708, &mut lp08),
        Some(status::OK)
    );
    assert_eq!(lp08[0], 3);
    let mut lp04 = [0xAAu8; 1];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_LPWR_A7_A704, &mut lp04),
        Some(status::OK)
    );
    assert_eq!(lp04[0], 0);

    // 6. 0x2080e02c PERF set mode (0 -> OK, nonzero -> NOT_SUPPORTED)
    let mut e2c_0 = [0u8; 1];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_E0_E02C, &mut e2c_0),
        Some(status::OK)
    );
    let mut e2c_1 = [1u8; 1];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_E0_E02C, &mut e2c_1),
        Some(status::NOT_SUPPORTED)
    );

    // 7. Zero-fill & exact-status controls
    let mut g8161 = std::vec![0xAAu8; 952];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_GPU_81_8161, &mut g8161),
        Some(status::OK)
    );
    assert!(g8161.iter().all(|&b| b == 0));

    let mut a090 = [0xAAu8; 16];
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_PERF_A090, &mut a090),
        Some(status::OK)
    );
    assert_eq!(&a090[0..4], &[0u8; 4]);
    assert_eq!(&a090[4..16], &[0xAAu8; 12]);

    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_DEV_CIPHER_1207, &mut []),
        Some(status::NOT_SUPPORTED)
    );
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_BIOS_080B, &mut []),
        Some(status::NOT_READY)
    );
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_INTERNAL_0AD4, &mut []),
        Some(status::INVALID_POINTER)
    );
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_LPWR_2802, &mut []),
        Some(status::INVALID_REQUEST)
    );
    assert_eq!(
        ctrl_ext2::dispatch(ctrl_ext2::CMD_CE_2A11, &mut []),
        Some(status::INSUFFICIENT_RESOURCES)
    );
    assert_eq!(ctrl_ext2::dispatch(0xDEAD_BEEF, &mut []), None);
}

#[test]
fn ctrl_ext3_and_ctrl_ext4_rea_verified_handlers() {
    use crate::rmapi::{ctrl_ext3, ctrl_ext4};

    // 1. 0x20800112 (mask 0x1f00_0001 -> OK, 0 -> INVALID_POINTER)
    let mut b0112 = [0u8; 12];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_GPU_0112, &mut b0112),
        Some(status::INVALID_POINTER)
    );
    b0112[0] = 1;
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_GPU_0112, &mut b0112),
        Some(status::OK)
    );

    // 2. 0x20800162 (byte 0 = 0, byte 17 = 1, OK)
    let mut b0162 = [0xAAu8; 18];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_GPU_0162, &mut b0162),
        Some(status::OK)
    );
    assert_eq!(b0162[0], 0);
    assert_eq!(b0162[17], 1);
    assert_eq!(b0162[1], 0xAA);

    // 3. 0x20800194 & 0x2080133b (off0 == 0 -> NOT_SUPPORTED, else INVALID_ARGUMENT)
    let mut z4 = [0u8; 8];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_GPU_0194, &mut z4),
        Some(status::NOT_SUPPORTED)
    );
    z4[0] = 1;
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_FB_133B, &mut z4),
        Some(status::INVALID_ARGUMENT)
    );

    // 4. 0x20800ab3 (9 u64s at stride 16: all 0 -> INVALID_STATE, any nonzero -> INVALID_OBJECT)
    let mut b_ab3 = [0u8; 144];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_INTERNAL_0AB3, &mut b_ab3),
        Some(status::INVALID_STATE)
    );
    b_ab3[16] = 1;
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_INTERNAL_0AB3, &mut b_ab3),
        Some(status::INVALID_OBJECT)
    );

    // 5. 0x20800adc (clears [8], [12..16], [16], [20..24], returns NOT_SUPPORTED)
    let mut b_adc = [0xAAu8; 24];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_INTERNAL_0ADC, &mut b_adc),
        Some(status::NOT_SUPPORTED)
    );
    assert_eq!(b_adc[8], 0);
    assert_eq!(&b_adc[12..16], &[0u8; 4]);
    assert_eq!(b_adc[16], 0);
    assert_eq!(&b_adc[20..24], &[0u8; 4]);
    assert_eq!(b_adc[0], 0xAA);

    // 6. 0x20803039 (writes NVLINK fields at [0x60..0xaa], OK)
    let mut b3039 = [0xAAu8; 176];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_NVLINK_3039, &mut b3039),
        Some(status::OK)
    );
    assert_eq!(&b3039[0x60..0x64], &[0u8; 4]);
    assert_eq!(b3039[0x68], 1);
    assert_eq!(b3039[0x80], 1);
    assert_eq!(b3039[0x98], 1);
    assert_eq!(b3039[0xa8], 0);
    assert_eq!(b3039[0xa9], 0);

    // 7. 0x20803b01 & 0x20803b02 (off 0x108 > 0x20 -> INVALID_ARGUMENT, else writes 0x56 at 0x104)
    let mut b3b = [0u8; 268];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_BIF3B_3B01, &mut b3b),
        Some(status::NOT_SUPPORTED)
    );
    assert_eq!(
        u32::from_le_bytes([b3b[0x104], b3b[0x105], b3b[0x106], b3b[0x107]]),
        0x56
    );
    b3b[0x108] = 0x21;
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_BIF3B_3B02, &mut b3b),
        Some(status::INVALID_ARGUMENT)
    );

    // 8. 0x2080a703 (GV100 LPWR masks: u32@0=0xff, u32@8=0, u32@12=0x7b)
    let mut ba703 = [0xAAu8; 16];
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_LPWR_A7_A703, &mut ba703),
        Some(status::OK)
    );
    assert_eq!(
        u32::from_le_bytes([ba703[0], ba703[1], ba703[2], ba703[3]]),
        0xff
    );
    assert_eq!(
        u32::from_le_bytes([ba703[8], ba703[9], ba703[10], ba703[11]]),
        0
    );
    assert_eq!(
        u32::from_le_bytes([ba703[12], ba703[13], ba703[14], ba703[15]]),
        0x7b
    );

    // 9. 0x2080a072 (1|2 -> u32@4=1, OK; else INVALID_ARGUMENT)
    let mut ba072 = [0u8; 8];
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_PERF_A072, &mut ba072),
        Some(status::INVALID_ARGUMENT)
    );
    ba072[0] = 1;
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_PERF_A072, &mut ba072),
        Some(status::OK)
    );
    assert_eq!(
        u32::from_le_bytes([ba072[4], ba072[5], ba072[6], ba072[7]]),
        1
    );

    // 10. 0x2080e0d6 (byte0==0 -> INVALID_STATE; byte1>8 -> INVALID_ARGUMENT; valid -> OK)
    let mut be0d6 = [0u8; 68];
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_PERF_E0_E0D6, &mut be0d6),
        Some(status::INVALID_STATE)
    );
    be0d6[0] = 1;
    be0d6[1] = 9;
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_PERF_E0_E0D6, &mut be0d6),
        Some(status::INVALID_ARGUMENT)
    );
    be0d6[1] = 1;
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_PERF_E0_E0D6, &mut be0d6),
        Some(status::OK)
    );

    // 11. Zero-fill controls in ctrl_ext3 & ctrl_ext4
    let mut b0aaf = [0xAAu8; 3];
    assert_eq!(
        ctrl_ext3::dispatch(ctrl_ext3::CMD_INTERNAL_0AAF, &mut b0aaf),
        Some(status::OK)
    );
    assert_eq!(b0aaf, [0, 0, 0]);
    let mut ba702 = [0xAAu8; 4];
    assert_eq!(
        ctrl_ext4::dispatch(ctrl_ext4::CMD_LPWR_A7_A702, &mut ba702),
        Some(status::OK)
    );
    assert_eq!(ba702, [0, 0, 0, 0]);

    // 12. Unknown command returns None
    assert_eq!(ctrl_ext3::dispatch(0xDEAD_BEEF, &mut []), None);
    assert_eq!(ctrl_ext4::dispatch(0xDEAD_BEEF, &mut []), None);
}

#[test]
fn ctrl_ext5_and_ext6_rea_verified_handlers() {
    use crate::rmapi::{ctrl_ext5, ctrl_ext6};

    // 1. 0x00802007 (0 -> INVALID_REQUEST, nonzero -> INVALID_STATE)
    let mut b1 = [0u8; 1];
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_DEV_INTERNAL_2007, &mut b1),
        Some(status::INVALID_REQUEST)
    );
    b1[0] = 1;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_DEV_INTERNAL_2007, &mut b1),
        Some(status::INVALID_STATE)
    );

    // 2. 0x00802009 (0 -> INVALID_REQUEST, nonzero -> OK)
    b1[0] = 0;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_DEV_INTERNAL_2009, &mut b1),
        Some(status::INVALID_REQUEST)
    );
    b1[0] = 1;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_DEV_INTERNAL_2009, &mut b1),
        Some(status::OK)
    );

    // 3. 0x00809910 (writes 2 at [0], OK) & 0x00809905/0x00809906 (zero-fill [0], OK)
    b1[0] = 0xAA;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_DEV_PERF99_9910, &mut b1),
        Some(status::OK)
    );
    assert_eq!(b1[0], 2);
    b1[0] = 0xAA;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_DEV_PERF99_9905, &mut b1),
        Some(status::OK)
    );
    assert_eq!(b1[0], 0);

    // 4. 0x2080018b (zeroes u32@0x24, returns NOT_SUPPORTED)
    let mut b40 = [0xAAu8; 40];
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_GPU_018B, &mut b40),
        Some(status::NOT_SUPPORTED)
    );
    assert_eq!(&b40[0x24..0x28], &[0u8; 4]);
    assert_eq!(b40[0], 0xAA);

    // 5. 0x20800a81 (writes u32@0 = 1, OK) & 0x20800a98 (0 -> ILLEGAL_ACTION, nz -> OK)
    let mut b4 = [0xAAu8; 4];
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_INTERNAL_0A81, &mut b4),
        Some(status::OK)
    );
    assert_eq!(u32::from_le_bytes(b4), 1);
    b1[0] = 0;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_INTERNAL_0A98, &mut b1),
        Some(status::ILLEGAL_ACTION)
    );
    b1[0] = 1;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_INTERNAL_0A98, &mut b1),
        Some(status::OK)
    );

    // 6. 0x20800abf (u32@0x30==0 || u32@0x48==0 -> INVALID_ARGUMENT, else INVALID_STATE)
    let mut b96 = [0u8; 96];
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_INTERNAL_0ABF, &mut b96),
        Some(status::INVALID_ARGUMENT)
    );
    b96[0x30] = 1;
    b96[0x48] = 1;
    assert_eq!(
        ctrl_ext5::dispatch(ctrl_ext5::CMD_INTERNAL_0ABF, &mut b96),
        Some(status::INVALID_STATE)
    );

    // 7. 0x20801109 (0 -> OK, >0x100 -> INVALID_PARAM_STRUCT)
    let mut b1109 = [0u8; 16];
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FIFO_1109, &mut b1109),
        Some(status::OK)
    );
    b1109[0..4].copy_from_slice(&0x101u32.to_le_bytes());
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FIFO_1109, &mut b1109),
        Some(status::INVALID_PARAM_STRUCT)
    );

    // 8. 0x20801121 (0 -> NOT_SUPPORTED, nz -> INVALID_ARGUMENT)
    let mut b1121 = [0u8; 24];
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FIFO_1121, &mut b1121),
        Some(status::NOT_SUPPORTED)
    );
    b1121[0] = 1;
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FIFO_1121, &mut b1121),
        Some(status::INVALID_ARGUMENT)
    );

    // 9. 0x20801346 (0 -> NvStatus(0x10006), >0x78 -> INVALID_ARGUMENT)
    let mut b1346 = [0u8; 16];
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FB_1346, &mut b1346),
        Some(nv_rs_abi::NvStatus(0x10006))
    );
    b1346[0] = 0x79;
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FB_1346, &mut b1346),
        Some(status::INVALID_ARGUMENT)
    );

    // 10. 0x20801351 (u32@24 <= 0x40 -> OK, > 0x40 -> INVALID_ARGUMENT)
    let mut b1351 = [0u8; 32];
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FB_1351, &mut b1351),
        Some(status::OK)
    );
    b1351[24] = 0x41;
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_FB_1351, &mut b1351),
        Some(status::INVALID_ARGUMENT)
    );

    // 11. 0x2080303b, 0x20803044, 0x20803088 NVLink handlers
    let mut b303b = [0xAAu8; 32];
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_NVLINK_303B, &mut b303b),
        Some(status::OK)
    );
    assert_eq!(b303b[8], 1);
    assert_eq!(&b303b[20..24], &[0u8; 4]);

    let mut b3088 = [0xAAu8; 56];
    assert_eq!(
        ctrl_ext6::dispatch(ctrl_ext6::CMD_NVLINK_3088, &mut b3088),
        Some(status::OK)
    );
    assert_eq!(&b3088[4..14], &[0u8; 10]);
    assert_eq!(
        u32::from_le_bytes([b3088[24], b3088[25], b3088[26], b3088[27]]),
        2
    );
    assert_eq!(&b3088[48..52], &[0u8; 4]);

    // 12. Unknown command returns None
    assert_eq!(ctrl_ext5::dispatch(0xDEAD_BEEF, &mut []), None);
    assert_eq!(ctrl_ext6::dispatch(0xDEAD_BEEF, &mut []), None);
}

#[test]
fn ctrl_ext7_and_ext8_rea_verified_handlers() {
    use super::{ctrl_ext7, ctrl_ext8};

    // 1. 0x00000104 (_nv019692rm): 4x 0xffffffff + "Unknown\0" at 20, 52, 84, 116
    let mut b104 = [0xAAu8; 152];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0104, &mut b104),
        Some(status::OK)
    );
    assert_eq!(&b104[0..16], &[0xffu8; 16]);
    assert_eq!(&b104[20..28], b"Unknown\0");
    assert_eq!(&b104[116..124], b"Unknown\0");
    assert_eq!(&b104[148..152], &[0u8; 4]);

    // 2. 0x00000108 (_nv019693rm): 18 system classes
    let mut b108 = [0xAAu8; 132];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0108, &mut b108),
        Some(status::OK)
    );
    assert_eq!(
        u32::from_le_bytes([b108[0], b108[1], b108[2], b108[3]]),
        0x11
    );
    assert_eq!(
        u32::from_le_bytes([b108[4], b108[5], b108[6], b108[7]]),
        0x900e
    );
    assert_eq!(
        u32::from_le_bytes([b108[68], b108[69], b108[70], b108[71]]),
        0xcb33
    );

    // 3. 0x00000110 (_nv019722rm): 0 -> INVALID_REQUEST, 1 -> OK, else -> INVALID_ARGUMENT
    let mut b110 = [0u8; 12];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0110, &mut b110),
        Some(status::INVALID_REQUEST)
    );
    b110[0] = 1;
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0110, &mut b110),
        Some(status::OK)
    );
    b110[0] = 2;
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0110, &mut b110),
        Some(status::INVALID_ARGUMENT)
    );

    // 4. 0x00000137 (_nv019736rm): version tuple (1, 0x12, 1, 0x1a)
    let mut b137 = [0xAAu8; 16];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0137, &mut b137),
        Some(status::OK)
    );
    assert_eq!(&b137[0..8], &[1, 0, 0x12, 0, 1, 0, 0x1a, 0]);
    assert_eq!(&b137[8..16], &[0u8; 8]);

    // 5. 0x00000204 (_nv019624rm) & 0x00000210 (_nv019641rm)
    let mut b204 = [0xAAu8; 4];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0204, &mut b204),
        Some(status::OK)
    );
    assert_eq!(u32::from_le_bytes(b204), 1);

    let mut b210 = [0u8; 24];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0210, &mut b210),
        Some(status::OK)
    );
    assert_eq!(u32::from_le_bytes([b210[0], b210[1], b210[2], b210[3]]), 1);
    b210.fill(0xAA);
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_ROOT_0210, &mut b210),
        Some(status::INVALID_ARGUMENT)
    );

    // 6. 0x20801354 (_nv057680rm): bytes [0]=0, [1]=1, zeroes [8..24]
    let mut b1354 = [0xAAu8; 24];
    assert_eq!(
        ctrl_ext7::dispatch(ctrl_ext7::CMD_SUBDEV_1354, &mut b1354),
        Some(status::OK)
    );
    assert_eq!(b1354[0], 0);
    assert_eq!(b1354[1], 1);
    assert_eq!(&b1354[8..24], &[0u8; 16]);

    // 7. 0x20810101 (_nv017859rm): 0xdeadbeef -> 0xffffffff + OK, else 0xffff
    let mut b8101 = [0u8; 4];
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_SUBBIN_0101, &mut b8101),
        Some(nv_rs_abi::NvStatus(0xffff))
    );
    b8101.copy_from_slice(&0xdead_beefu32.to_le_bytes());
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_SUBBIN_0101, &mut b8101),
        Some(status::OK)
    );
    assert_eq!(u32::from_le_bytes(b8101), 0xffff_ffff);

    // 8. 0x208f0704 (_nv022575rm): 0/1 -> u32@4=0 + OK, else 0x2c
    let mut b0704 = [0u8; 8];
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_DIAG_0704, &mut b0704),
        Some(status::OK)
    );
    b0704[0] = 2;
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_DIAG_0704, &mut b0704),
        Some(nv_rs_abi::NvStatus(0x2c))
    );

    // 9. 0x30f10101 & 0x30f10106 GSYNC handlers
    let mut b30f1 = [0xAAu8; 8];
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_GSYNC_0101, &mut b30f1),
        Some(status::OK)
    );
    assert_eq!(u64::from_le_bytes(b30f1), 1);

    let mut b30f6 = [0xAAu8; 52];
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_GSYNC_0106, &mut b30f6),
        Some(status::OK)
    );
    assert_eq!(&b30f6[0..4], &[0xffu8; 4]);
    assert_eq!(&b30f6[48..52], &[0u8; 4]);

    // 10. 0x83de0408 (_nv056718rm) & 0xa081011b (_nv060550rm)
    let mut b83 = [0u8; 8];
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_DBG_0408, &mut b83),
        Some(status::OK)
    );
    b83[4] = 101;
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_DBG_0408, &mut b83),
        Some(status::INVALID_ARGUMENT)
    );

    let mut ba0 = [0xAAu8; 56];
    assert_eq!(
        ctrl_ext8::dispatch(ctrl_ext8::CMD_VGPUCFG_011B, &mut ba0),
        Some(status::OK)
    );
    assert_eq!(ba0[0], 0);
    assert_eq!(&ba0[2..4], &[0xff, 0xff]);

    // 11. Unknown command returns None
    assert_eq!(ctrl_ext7::dispatch(0xDEAD_BEEF, &mut []), None);
    assert_eq!(ctrl_ext8::dispatch(0xDEAD_BEEF, &mut []), None);
}

#[test]
fn ctrl_ext9_and_ext10_complete_100pct_580_table() {
    use crate::rmapi::{client, control_table, ctrl_ext10, ctrl_ext9, gpu};
    use std::collections::BTreeSet;

    // 1. Verify 100.0% coverage of all 2,096 unique control IDs in 580.178.04 control_table::METHODS
    //    across gpu::IMPLEMENTED (2,077) + client::IMPLEMENTED (19 in table) with 0 duplicates.
    let table_ids: BTreeSet<u32> = control_table::METHODS.iter().map(|m| m.id).collect();
    assert_eq!(table_ids.len(), 2096);

    let mut seen = BTreeSet::new();
    for &id in &gpu::IMPLEMENTED {
        assert!(seen.insert(id), "duplicate in gpu::IMPLEMENTED: 0x{id:08x}");
        assert!(
            table_ids.contains(&id),
            "gpu::IMPLEMENTED id 0x{id:08x} missing from control_table"
        );
    }
    let mut client_in_table = 0usize;
    for &id in &client::IMPLEMENTED {
        if table_ids.contains(&id) {
            assert!(
                seen.insert(id),
                "overlap between client::IMPLEMENTED and gpu::IMPLEMENTED: 0x{id:08x}"
            );
            client_in_table += 1;
        }
    }
    assert_eq!(gpu::IMPLEMENTED.len(), 2077);
    assert_eq!(client_in_table, 19);
    assert_eq!(seen.len(), 2096);
    assert_eq!(seen, table_ids);

    // 2. ctrl_ext9 Display Common (0x0073xxxx) REA-verified handlers
    let mut b0101 = [0xAAu8; 2];
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_0101, &mut b0101),
        Some(status::OK)
    );
    assert_eq!(b0101, [0, 0]);

    let mut b0103 = [0xAAu8; 32];
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_0103, &mut b0103),
        Some(status::INVALID_ARGUMENT)
    );
    assert_eq!(&b0103[8..12], &[0xff; 4]);
    assert_eq!(&b0103[12..14], &[0, 0]);
    assert_eq!(&b0103[16..24], &[0xff; 8]);
    assert_eq!(b0103[24], 0);
    assert_eq!(&b0103[28..32], &[0xff; 4]);

    let mut b0111 = [0xAAu8; 8];
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_0111, &mut b0111),
        Some(status::OK)
    );
    assert_eq!(
        u32::from_le_bytes([b0111[4], b0111[5], b0111[6], b0111[7]]),
        2
    );

    let mut b1153 = [0u8; 12];
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_1153, &mut b1153),
        Some(status::NOT_SUPPORTED)
    );
    assert_eq!(&b1153[8..12], &[0xff; 4]);
    let mut b1153_bad = [0xAAu8; 12];
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_1153, &mut b1153_bad),
        Some(status::INVALID_ARGUMENT)
    );
    assert_eq!(&b1153_bad[8..12], &[0xAA; 4]);

    let mut b0102 = [0u8; 12];
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_0102, &mut b0102),
        Some(status::OK)
    );
    b0102[0] = 1;
    assert_eq!(
        ctrl_ext9::dispatch(ctrl_ext9::CMD_DISP73_0102, &mut b0102),
        Some(status::INVALID_ARGUMENT)
    );

    // 3. ctrl_ext10 Remaining Class controls REA-verified handlers
    let mut b2082 = 0xDEAD_BEEFu32.to_le_bytes();
    assert_eq!(
        ctrl_ext10::dispatch(ctrl_ext10::CMD_CLS_2082_0101, &mut b2082),
        Some(status::OK)
    );
    assert_eq!(u32::from_le_bytes(b2082), 0xF0F0_F0F0);
    let mut b2082_bad = [0u8; 4];
    assert_eq!(
        ctrl_ext10::dispatch(ctrl_ext10::CMD_CLS_2082_0101, &mut b2082_bad),
        Some(nv_rs_abi::NvStatus(0xffff))
    );

    assert_eq!(
        ctrl_ext10::dispatch(ctrl_ext10::CMD_CLS_000F_0101, &mut []),
        Some(status::OK)
    );
    assert_eq!(
        ctrl_ext10::dispatch(ctrl_ext10::CMD_CLS_CBCA_0102, &mut []),
        Some(status::OK)
    );
    let mut bc365 = [0xAAu8; 4];
    assert_eq!(
        ctrl_ext10::dispatch(ctrl_ext10::CMD_CLS_C365_0105, &mut bc365),
        Some(status::OK)
    );
    assert_eq!(bc365, [0; 4]);

    let mut bf804 = [0xAAu8; 528];
    assert_eq!(
        ctrl_ext10::dispatch(ctrl_ext10::CMD_CLS_00F8_0104, &mut bf804),
        Some(status::INVALID_ARGUMENT)
    );
    assert_eq!(&bf804[0x208..0x20a], &[0, 0]);

    // 4. Unknown command returns None
    assert_eq!(ctrl_ext9::dispatch(0xDEAD_BEEF, &mut []), None);
    assert_eq!(ctrl_ext10::dispatch(0xDEAD_BEEF, &mut []), None);
}

#[test]
fn r620_ga106_local_subdevice_controls_name_arch_and_fb_info() {
    use super::node::{Call, Step};
    use super::server::Caller;
    use super::status;

    let mut node: ControlNode<8, 32> = ControlNode::new();
    let gpu_id = 0x0000_0700;
    let mut facts = GpuFacts::new(0x1760_00a1, 0x2504_10de, 0x397d_1462, 0xa1);
    facts.bars = Some(PciBars {
        bar0: 0xf600_0000,
        bar0_size: 16 << 20,
        bar1: 0x40_0000_0000,
        bar1_size: 256 << 20,
        bar2: 0x44_0000_0000,
        bar2_size: 32 << 20,
    });
    assert_eq!(
        node.gpus.add(Gpu {
            card: CardInfo {
                valid: 0,
                pci_info: PciInfo {
                    domain: 0,
                    bus: 7,
                    slot: 0,
                    function: 0,
                    vendor_id: 0x10de,
                    device_id: 0x2504,
                },
                gpu_id,
                interrupt_line: 16,
                reg_address: 0xf600_0000,
                reg_size: 16 << 20,
                fb_address: 0x40_0000_0000,
                fb_size: 256 << 20,
                minor_number: 0,
                dev_name: [0; 10],
            },
            extra: 0,
            excluded: false,
            attached: None,
            facts: Some(facts),
            opens: 0,
        }),
        Ok(0)
    );
    assert_eq!(node.gpu_open(0), Ok(()));
    let mut gsp_name = [0u8; 64];
    gsp_name[..23].copy_from_slice(b"NVIDIA GeForce RTX 3060");
    let mut gsp_short_name = [0u8; 64];
    gsp_short_name[..12].copy_from_slice(b"GA106-300-A1");
    let gsp_uuid = [0x11u8; 16];
    node.set_gpu_gsp_static_info_by_id(gpu_id, gsp_uuid, gsp_name);
    node.set_gpu_gsp_extended_info_by_id(gpu_id, gsp_short_name, 2);
    if let Some(facts) = node.gpus.facts_mut(gpu_id) {
        facts.video = Some(crate::rmapi::memory::VideoRegion {
            base: 0,
            last: (12u64 << 30) - 0x2000_0001,
        });
    }

    let caller = Caller {
        owner: 1,
        pid: 1000,
        admin: true,
        gpu_access: 1,
        pinned: false,
    };
    let exec_alloc =
        |node: &mut ControlNode<8, 32>, parent: u32, h: u32, cls: u32, p: &mut [u8]| {
            let mut top = [0u8; 0x20];
            top[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
            top[4..8].copy_from_slice(&parent.to_le_bytes());
            top[8..12].copy_from_slice(&h.to_le_bytes());
            top[12..16].copy_from_slice(&cls.to_le_bytes());
            if !p.is_empty() {
                top[16..24].copy_from_slice(&0x7ffe_1000u64.to_le_bytes());
            }
            let mut writes = UserWrites::default();
            assert_eq!(
                node.execute(
                    &Call {
                        caller,
                        escape: 0x2b,
                        control_node: true,
                    },
                    &mut top,
                    p,
                    &mut writes,
                ),
                0
            );
            u32::from_le_bytes(top[28..32].try_into().unwrap())
        };
    assert_eq!(exec_alloc(&mut node, 0, 0xc1d0_0001, 0x0000, &mut []), 0);
    let mut dev_p = [0u8; 0x38];
    assert_eq!(
        exec_alloc(&mut node, 0xc1d0_0001, 0x0001_0001, 0x0080, &mut dev_p),
        0
    );
    let mut sub_p = [0u8; 4];
    assert_eq!(
        exec_alloc(&mut node, 0x0001_0001, 0x0002_0001, 0x2080, &mut sub_p),
        0
    );

    let run_ctrl = |node: &mut ControlNode<8, 32>, cmd: u32, p: &mut [u8]| -> u32 {
        let mut top = [0u8; 0x20];
        top[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
        top[4..8].copy_from_slice(&0x0002_0001u32.to_le_bytes());
        top[8..12].copy_from_slice(&cmd.to_le_bytes());
        top[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
        top[24..28].copy_from_slice(&(p.len() as u32).to_le_bytes());
        let call = Call {
            caller,
            escape: 0x2a,
            control_node: true,
        };
        assert_eq!(
            node.prepare(&call, &mut top),
            Step::Copy {
                address: 0x7ffe_2000,
                len: p.len(),
            }
        );
        let mut writes = UserWrites::default();
        assert_eq!(node.execute(&call, &mut top, p, &mut writes), 0);
        u32::from_le_bytes(top[28..32].try_into().unwrap())
    };

    // 1. 0x2080_0110 R620 68-byte NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS
    let mut name68 = [0u8; 68];
    assert_eq!(run_ctrl(&mut node, 0x2080_0110, &mut name68), status::OK.0);
    assert_eq!(&name68[4..27], b"NVIDIA GeForce RTX 3060");
    assert_eq!(name68[27], 0);
    // Non-ASCII flags rejected on 68-byte R620 struct
    name68[0..4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        run_ctrl(&mut node, 0x2080_0110, &mut name68),
        status::INVALID_ARGUMENT.0
    );

    // Also keep 132-byte R580 compat working
    let mut name132 = [0u8; 132];
    assert_eq!(run_ctrl(&mut node, 0x2080_0110, &mut name132), status::OK.0);
    assert_eq!(&name132[4..27], b"NVIDIA GeForce RTX 3060");

    // 2. 0x2080_1701 NV2080_CTRL_CMD_MC_GET_ARCH_INFO on GA106 (0x170, 6, 0xa1, subrev=2)
    let mut arch = [0u8; 16];
    assert_eq!(run_ctrl(&mut node, 0x2080_1701, &mut arch), status::OK.0);
    assert_eq!(u32::from_le_bytes(arch[0..4].try_into().unwrap()), 0x170);
    assert_eq!(u32::from_le_bytes(arch[4..8].try_into().unwrap()), 6);
    assert_eq!(u32::from_le_bytes(arch[8..12].try_into().unwrap()), 0xa1);
    assert_eq!(arch[12], 2);

    // 2b. 0x2080_0111 NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING from GSP static config
    let mut short_name = [0u8; 64];
    assert_eq!(
        run_ctrl(&mut node, 0x2080_0111, &mut short_name),
        status::OK.0
    );
    assert_eq!(&short_name[..13], b"GA106-300-A1\0");

    // 3. 0x2080_1303 NV2080_CTRL_CMD_FB_GET_INFO_V2 with R620 indices (0x39, 0x0b, 0x0d, 0x08)
    let mut fb = [0u8; 1028];
    fb[0..4].copy_from_slice(&4u32.to_le_bytes());
    fb[4..8].copy_from_slice(&0x39u32.to_le_bytes()); // ACCESS_COUNTER_BUFFER_COUNT
    fb[12..16].copy_from_slice(&0x0bu32.to_le_bytes()); // BUS_WIDTH
    fb[20..24].copy_from_slice(&0x0du32.to_le_bytes()); // RAM_TYPE
    fb[28..32].copy_from_slice(&0x08u32.to_le_bytes()); // TOTAL_RAM_SIZE
    assert_eq!(run_ctrl(&mut node, 0x2080_1303, &mut fb), status::OK.0);
    assert_eq!(u32::from_le_bytes(fb[8..12].try_into().unwrap()), 0);
    assert_eq!(u32::from_le_bytes(fb[16..20].try_into().unwrap()), 192);
    assert_eq!(u32::from_le_bytes(fb[24..28].try_into().unwrap()), 0x11);
    assert_eq!(
        u32::from_le_bytes(fb[32..36].try_into().unwrap()),
        12 * 1024 * 1024
    );
}

#[test]
fn memory_mapper_alloc_and_controls_work() {
    use super::memory::{MappingContext, OsMemory, OsToken};
    use super::node::{Call, Step};
    use nv_rs_abi::NvStatus;

    struct FakeSysmemOs {
        buf: [u8; 4096],
    }
    impl OsMemory for FakeSysmemOs {
        fn alloc_pages(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: bool,
            _: u32,
            _: i32,
        ) -> Result<OsToken, NvStatus> {
            Ok(1)
        }
        fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
        fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
            Ok(())
        }
        fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
        fn user_map(
            &mut self,
            _: OsToken,
            _: u64,
            _: u32,
            _: u64,
            _: u32,
        ) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn user_unmap(&mut self, _: OsToken, _: u64) {}
        fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
            None
        }
        fn add_context(&mut self, _: &MappingContext) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
        fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: bool,
        ) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
        fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
            status::OK
        }
        fn flush_gpu_cache(&mut self, _: u32) {}
        fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unmap_video(&mut self, _: u32, _: u64) {}
        fn kernel_write(&mut self, _: u32, _: OsToken, offset: u64, bytes: &[u8]) -> NvStatus {
            let off = offset as usize;
            self.buf[off..off + bytes.len()].copy_from_slice(bytes);
            status::OK
        }
        fn kernel_read(&mut self, _: u32, _: OsToken, offset: u64, bytes: &mut [u8]) -> NvStatus {
            let off = offset as usize;
            bytes.copy_from_slice(&self.buf[off..off + bytes.len()]);
            status::OK
        }
    }

    let mut node: ControlNode<8, 32> = ControlNode::new();
    let gpu_id = 0x0000_0700;
    let mut facts = GpuFacts::new(0x1760_00a1, 0x2504_10de, 0x397d_1462, 0xa1);
    facts.bars = Some(PciBars {
        bar0: 0xf600_0000,
        bar0_size: 16 << 20,
        bar1: 0x40_0000_0000,
        bar1_size: 256 << 20,
        bar2: 0x44_0000_0000,
        bar2_size: 32 << 20,
    });
    assert_eq!(
        node.gpus.add(Gpu {
            card: CardInfo {
                valid: 0,
                pci_info: PciInfo {
                    domain: 0,
                    bus: 7,
                    slot: 0,
                    function: 0,
                    vendor_id: 0x10de,
                    device_id: 0x2504,
                },
                gpu_id,
                interrupt_line: 16,
                reg_address: 0xf600_0000,
                reg_size: 16 << 20,
                fb_address: 0x40_0000_0000,
                fb_size: 256 << 20,
                minor_number: 0,
                dev_name: [0; 10],
            },
            extra: 0,
            excluded: false,
            attached: None,
            facts: Some(facts),
            opens: 0,
        }),
        Ok(0)
    );
    assert_eq!(node.gpu_open(0), Ok(()));

    let caller = Caller {
        owner: 1,
        pid: 1,
        admin: false,
        gpu_access: 1,
        pinned: false,
    };
    let exec_alloc = |node: &mut ControlNode<8, 32>,
                      parent: u32,
                      handle: u32,
                      class: u32,
                      p: &mut [u8]|
     -> u32 {
        let mut top = [0u8; 0x30];
        top[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
        top[4..8].copy_from_slice(&parent.to_le_bytes());
        top[8..12].copy_from_slice(&handle.to_le_bytes());
        top[12..16].copy_from_slice(&class.to_le_bytes());
        if !p.is_empty() {
            top[16..24].copy_from_slice(&0x7ffe_1000u64.to_le_bytes());
        }
        let call = Call {
            caller,
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        let mut writes = UserWrites::default();
        assert_eq!(node.execute(&call, &mut top, p, &mut writes), 0);
        u32::from_le_bytes(top[40..44].try_into().unwrap())
    };

    assert_eq!(exec_alloc(&mut node, 0, 0xc1d0_0001, 0x0000, &mut []), 0);
    let mut dev_p = [0u8; 0x38];
    assert_eq!(
        exec_alloc(&mut node, 0xc1d0_0001, 0x0001_0001, 0x0080, &mut dev_p),
        0
    );
    let mut sub_p = [0u8; 4];
    assert_eq!(
        exec_alloc(&mut node, 0x0001_0001, 0x0002_0001, 0x2080, &mut sub_p),
        0
    );

    let mut os = FakeSysmemOs { buf: [0u8; 4096] };
    let mut sys_p = [0u8; 128];
    sys_p[0..4].copy_from_slice(&0x1234u32.to_le_bytes());
    sys_p[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes());
    sys_p[64..72].copy_from_slice(&4096u64.to_le_bytes());
    let mut top = [0u8; 0x30];
    top[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    top[4..8].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    top[8..12].copy_from_slice(&0x0003_0001u32.to_le_bytes());
    top[12..16].copy_from_slice(&0x003eu32.to_le_bytes());
    top[16..24].copy_from_slice(&0x7ffe_1000u64.to_le_bytes());
    let mut writes = UserWrites::default();
    assert_eq!(
        node.execute_with(
            &mut os,
            &Call {
                caller,
                escape: escape::RM_ALLOC,
                control_node: true,
            },
            &mut top,
            &mut sys_p,
            &mut writes
        ),
        0
    );
    assert_eq!(u32::from_le_bytes(top[40..44].try_into().unwrap()), 0);

    let mut virt_p = [0u8; 128];
    virt_p[0..4].copy_from_slice(&0x1234u32.to_le_bytes());
    virt_p[8..12].copy_from_slice(&(0x8_0000u32 | 0x400u32).to_le_bytes());
    virt_p[24..28].copy_from_slice(&(2u32 << 23).to_le_bytes());
    virt_p[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
    assert_eq!(
        exec_alloc(&mut node, 0x0001_0001, 0x0004_0001, 0x50a0, &mut virt_p),
        0
    );

    let mut da_p = [0u8; 16];
    da_p[0..4].copy_from_slice(&0x0003_0001u32.to_le_bytes());
    assert_eq!(
        exec_alloc(&mut node, 0x0002_0001, 0x00da_0001, 0x00da, &mut da_p),
        0
    );

    let mut fe_p = [0u8; 24];
    fe_p[0..4].copy_from_slice(&0x00da_0001u32.to_le_bytes());
    fe_p[4..8].copy_from_slice(&64u32.to_le_bytes());
    fe_p[8..12].copy_from_slice(&0x0003_0001u32.to_le_bytes());
    assert_eq!(
        exec_alloc(&mut node, 0x0002_0001, 0x00fe_0001, 0x00fe, &mut fe_p),
        0
    );

    let mut run_ctrl = |cmd: u32, p: &mut [u8]| -> u32 {
        let mut ctop = [0u8; 0x20];
        ctop[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
        ctop[4..8].copy_from_slice(&0x00fe_0001u32.to_le_bytes());
        ctop[8..12].copy_from_slice(&cmd.to_le_bytes());
        ctop[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
        ctop[24..28].copy_from_slice(&(p.len() as u32).to_le_bytes());
        let call = Call {
            caller,
            escape: escape::RM_CONTROL,
            control_node: true,
        };
        assert_eq!(
            node.prepare(&call, &mut ctop),
            Step::Copy {
                address: 0x7ffe_2000,
                len: p.len(),
            }
        );
        let mut cwrites = UserWrites::default();
        assert_eq!(
            node.execute_with(&mut os, &call, &mut ctop, p, &mut cwrites),
            0
        );
        u32::from_le_bytes(ctop[28..32].try_into().unwrap())
    };

    let mut rq = 128u32.to_le_bytes();
    assert_eq!(run_ctrl(0x00fe_0102, &mut rq), status::OK.0);

    let mut sub = std::vec![0u8; 229392];
    sub[0..4].copy_from_slice(&4u32.to_le_bytes());
    sub[8..12].copy_from_slice(&1u32.to_le_bytes());
    sub[16..20].copy_from_slice(&0x0004_0001u32.to_le_bytes());
    sub[32..36].copy_from_slice(&0x0003_0001u32.to_le_bytes());
    sub[48..56].copy_from_slice(&0x1000u64.to_le_bytes());
    let o1 = 8 + 56;
    sub[o1..o1 + 4].copy_from_slice(&4u32.to_le_bytes());
    sub[o1 + 16..o1 + 24].copy_from_slice(&5u64.to_le_bytes());
    let o2 = 8 + 2 * 56;
    sub[o2..o2 + 4].copy_from_slice(&3u32.to_le_bytes());
    sub[o2 + 16..o2 + 24].copy_from_slice(&5u64.to_le_bytes());
    let o3 = 8 + 3 * 56;
    sub[o3..o3 + 4].copy_from_slice(&2u32.to_le_bytes());
    sub[o3 + 8..o3 + 12].copy_from_slice(&0x0004_0001u32.to_le_bytes());
    sub[o3 + 24..o3 + 32].copy_from_slice(&0x1000u64.to_le_bytes());

    assert_eq!(run_ctrl(0x00fe_0101, &mut sub), status::OK.0);
    assert_eq!(
        u32::from_le_bytes(sub[0x38008..0x3800c].try_into().unwrap()),
        4
    );
    assert_eq!(u64::from_le_bytes(os.buf[0..8].try_into().unwrap()), 5);
}

#[test]
fn turing_plus_pte_kind_split_vas_reservation_device_default_and_async_mapper() {
    use crate::rmapi::channel::{
        ContextBuffer, Engine, GrObject, Instance, KernelIds, NoEngine, PageDir, Phase,
        RamfcPolicy, CONTEXT_BUFFERS, RUNQUEUES,
    };
    use crate::rmapi::memory::{self, MappingContext, OsMemory, OsToken, VideoRegion};
    use nv_rs_abi::NvStatus;

    struct MockOs {
        sem: [u8; 4096],
        sysmem_allocs: usize,
        next_tok: u64,
    }
    impl OsMemory for MockOs {
        fn alloc_pages(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: bool,
            _: u32,
            _: i32,
        ) -> Result<OsToken, NvStatus> {
            self.sysmem_allocs += 1;
            self.next_tok += 1;
            Ok(self.next_tok)
        }
        fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {
            self.sysmem_allocs -= 1;
        }
        fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
            Ok(())
        }
        fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
        fn user_map(
            &mut self,
            _: OsToken,
            _: u64,
            _: u32,
            _: u64,
            _: u32,
        ) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn user_unmap(&mut self, _: OsToken, _: u64) {}
        fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
            None
        }
        fn add_context(&mut self, _: &MappingContext) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
        fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: bool,
        ) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
        fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
            status::OK
        }
        fn flush_gpu_cache(&mut self, _: u32) {}
        fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unmap_video(&mut self, _: u32, _: u64) {}
        fn kernel_write(&mut self, _: u32, _: OsToken, offset: u64, bytes: &[u8]) -> NvStatus {
            let off = offset as usize;
            self.sem[off..off + bytes.len()].copy_from_slice(bytes);
            status::OK
        }
        fn kernel_read(&mut self, _: u32, _: OsToken, offset: u64, bytes: &mut [u8]) -> NvStatus {
            let off = offset as usize;
            bytes.copy_from_slice(&self.sem[off..off + bytes.len()]);
            status::OK
        }
    }

    #[derive(Default)]
    struct MockEngine {
        vram_maps: std::vec::Vec<(u64, u64, u64, u64, u8, bool, bool)>,
        sys_maps: std::vec::Vec<(u64, u64, u64, u64, u8, bool, bool)>,
        unmaps: std::vec::Vec<(u64, u64, u64)>,
    }
    impl Engine for MockEngine {
        fn present(&self, g: u32) -> bool {
            NoEngine.present(g)
        }
        fn kernel_ids(&mut self, g: u32) -> KernelIds {
            NoEngine.kernel_ids(g)
        }
        fn engine_runlist(&mut self, g: u32, e: u32) -> Option<u32> {
            NoEngine.engine_runlist(g, e)
        }
        fn ramfc_policy(&mut self, g: u32) -> RamfcPolicy {
            NoEngine.ramfc_policy(g)
        }
        fn timestamp(&mut self, g: u32) -> [u32; 2] {
            NoEngine.timestamp(g)
        }
        fn dummy_page(&mut self, g: u32) -> Option<u64> {
            NoEngine.dummy_page(g)
        }
        fn method_buffers_alloc(&mut self, g: u32, gr: u32) -> Result<[u64; RUNQUEUES], NvStatus> {
            NoEngine.method_buffers_alloc(g, gr)
        }
        fn method_buffers_free(&mut self, g: u32, gr: u32) {
            NoEngine.method_buffers_free(g, gr)
        }
        fn instance_alloc(&mut self, g: u32, ch: u32) -> Result<Instance, NvStatus> {
            NoEngine.instance_alloc(g, ch)
        }
        fn instance_free(&mut self, g: u32, ch: u32, i: Instance) {
            NoEngine.instance_free(g, ch, i)
        }
        fn instance_begin(&mut self, g: u32, i: Instance, p: Phase) -> NvStatus {
            NoEngine.instance_begin(g, i, p)
        }
        fn instance_end(&mut self, g: u32, i: Instance, p: Phase) {
            NoEngine.instance_end(g, i, p)
        }
        fn instance_zero(&mut self, g: u32, i: Instance, o: u32, b: u32) -> NvStatus {
            NoEngine.instance_zero(g, i, o, b)
        }
        fn instance_write(&mut self, g: u32, i: Instance, w: &[(u32, u32)]) -> NvStatus {
            NoEngine.instance_write(g, i, w)
        }
        fn instance_write64(&mut self, g: u32, i: Instance, o: u32, v: u64) -> NvStatus {
            NoEngine.instance_write64(g, i, o, v)
        }
        fn instance_flush(&mut self, g: u32, i: Instance) {
            NoEngine.instance_flush(g, i)
        }
        fn instance_modify(&mut self, g: u32, i: Instance, o: u32, c: u32, s: u32) -> NvStatus {
            NoEngine.instance_modify(g, i, o, c, s)
        }
        fn userd_clear(&mut self, g: u32, a: u64, b: u32) -> NvStatus {
            NoEngine.userd_clear(g, a, b)
        }
        fn bind(&mut self, g: u32, c: u32, w: u32) -> NvStatus {
            NoEngine.bind(g, c, w)
        }
        fn enable(&mut self, g: u32, c: u32) -> NvStatus {
            NoEngine.enable(g, c)
        }
        fn disable(&mut self, g: u32, c: u32) -> NvStatus {
            NoEngine.disable(g, c)
        }
        fn channel_idle(&mut self, g: u32, c: u32) {
            NoEngine.channel_idle(g, c)
        }
        fn unbind(&mut self, g: u32, c: u32) -> NvStatus {
            NoEngine.unbind(g, c)
        }
        fn channel_status(&mut self, g: u32, c: u32) -> u32 {
            NoEngine.channel_status(g, c)
        }
        fn bus_flush(&mut self, g: u32) {
            NoEngine.bus_flush(g)
        }
        fn runlist_flush(&mut self, g: u32) {
            NoEngine.runlist_flush(g)
        }
        fn runlist_begin(&mut self, g: u32, r: u32) -> NvStatus {
            NoEngine.runlist_begin(g, r)
        }
        fn runlist_group(&mut self, g: u32, h: [u32; 4]) -> NvStatus {
            NoEngine.runlist_group(g, h)
        }
        fn runlist_channel(&mut self, g: u32, e: [u32; 4]) -> NvStatus {
            NoEngine.runlist_channel(g, e)
        }
        fn runlist_submit(&mut self, g: u32, r: u32) -> NvStatus {
            NoEngine.runlist_submit(g, r)
        }
        fn timeslice_fields(&mut self, g: u32, us: u64) -> Result<(u8, u8), NvStatus> {
            NoEngine.timeslice_fields(g, us)
        }
        fn set_timeslice(&mut self, g: u32, r: Option<u32>, gr: u32, us: u64) -> NvStatus {
            NoEngine.set_timeslice(g, r, gr, us)
        }
        fn preempt_group(&mut self, g: u32, gr: u32, w: bool, t: Option<u32>) -> NvStatus {
            NoEngine.preempt_group(g, gr, w, t)
        }
        fn gr_object_alloc(&mut self, g: u32, o: &GrObject) -> NvStatus {
            NoEngine.gr_object_alloc(g, o)
        }
        fn gr_object_free(&mut self, g: u32, o: &GrObject) {
            NoEngine.gr_object_free(g, o)
        }
        fn gr_context_buffers(
            &mut self,
            g: u32,
            gr: u32,
            b: &mut [ContextBuffer; CONTEXT_BUFFERS],
        ) -> Result<usize, NvStatus> {
            NoEngine.gr_context_buffers(g, gr, b)
        }
        fn map_space_sysmem(&mut self, _: u32, _: u64, _: u64, _: u64, _: u64, _: u64) -> NvStatus {
            status::OK
        }
        fn map_space_sysmem_with_flags(
            &mut self,
            _: u32,
            pdb: u64,
            va: u64,
            _: u64,
            start_page: u64,
            page_count: u64,
            pte_kind: u8,
            read_only: bool,
            volatile: bool,
        ) -> NvStatus {
            self.sys_maps.push((
                pdb, va, start_page, page_count, pte_kind, read_only, volatile,
            ));
            status::OK
        }
        fn map_space_vram(&mut self, _: u32, _: u64, _: u64, _: u64, _: u64, _: u8) -> NvStatus {
            status::OK
        }
        fn map_space_vram_with_flags(
            &mut self,
            _: u32,
            pdb: u64,
            va: u64,
            vram_phys: u64,
            size: u64,
            pte_kind: u8,
            read_only: bool,
            volatile: bool,
        ) -> NvStatus {
            self.vram_maps
                .push((pdb, va, vram_phys, size, pte_kind, read_only, volatile));
            status::OK
        }
        fn unmap_space(&mut self, _: u32, pdb: u64, va: u64, size: u64) -> NvStatus {
            self.unmaps.push((pdb, va, size));
            status::OK
        }
    }

    // 1. Validate `resolve_mapping_pte_attrs` against virtual_mem.c / dev_mmu.h rules.
    assert_eq!(
        memory::resolve_mapping_pte_attrs(true, 0, 0, false, true, 0x06, 0x06),
        Ok((0x06, false, false))
    );
    // Sysmem defaults to VOL=1 (`gpu_cacheable = false`), or VOL=0 if NVOS46_FLAGS_GPU_CACHEABLE_YES (1 << 17).
    assert_eq!(
        memory::resolve_mapping_pte_attrs(true, 0, 0, true, false, 0, 0),
        Ok((0x06, false, true))
    );
    assert_eq!(
        memory::resolve_mapping_pte_attrs(true, 1 << 17, 0, true, false, 0, 0),
        Ok((0x06, false, false))
    );
    // GPU_CACHEABLE_NO (2 << 17) + READ_ONLY (1) sets VOL=1 and RO=1.
    assert_eq!(
        memory::resolve_mapping_pte_attrs(true, (2 << 17) | 1, 0, false, true, 0x06, 0x06),
        Ok((0x06, true, true))
    );
    // PAGE_KIND_OVERRIDE (0x8_0000) with compressible kind (0x08) on uncompressed backing downgrades to 0x06.
    assert_eq!(
        memory::resolve_mapping_pte_attrs(true, 0x8_0000, 0x08, false, true, 0x06, 0x06),
        Ok((0x06, false, false))
    );
    // PAGE_KIND_OVERRIDE + PAGE_KIND_VIRTUAL combined is rejected (`INVALID_ARGUMENT`).
    assert_eq!(
        memory::resolve_mapping_pte_attrs(true, 0x8_0000 | 0x08, 0x06, false, true, 0x06, 0x06),
        Err(status::INVALID_ARGUMENT)
    );
    // Unsupported kind override (0xfe) on Turing+ is rejected (`INVALID_ARGUMENT`).
    assert_eq!(
        memory::resolve_mapping_pte_attrs(true, 0x8_0000, 0xfe, false, true, 0x06, 0x06),
        Err(status::INVALID_ARGUMENT)
    );

    // 2. Set up GA106 ControlNode with Device default PDB and test:
    //    - VRAM alloc yields pte_kind = 0x06 and handles NONCONTIGUOUS (1) fallback.
    //    - SplitVAS 0x50a0 skips [0x1_0000_0000 .. 0x1_1fff_ffff] and rejects FIXED inside it.
    //    - DeviceDefault 0x90f1 (index 3) resolves PDB in 0x57 and 0x00fe.
    //    - 0x57 honors NVOS46_FLAGS_DMA_OFFSET_FIXED (0x8000) and pte_adjust.
    //    - 0x00fe_0101 queues on unmet SEMAPHORE_WAIT without setting b_error and drains on signal.
    let mut node: ControlNode<8, 32> = ControlNode::new();
    let gpu_id = 0x0000_0700;
    let mut facts = GpuFacts::new(0x1760_00a1, 0x2504_10de, 0x397d_1462, 0xa1);
    facts.video = Some(VideoRegion {
        base: 0,
        last: 0x3_ffff_ffff,
    });
    facts.bars = Some(PciBars {
        bar0: 0xf600_0000,
        bar0_size: 16 << 20,
        bar1: 0x40_0000_0000,
        bar1_size: 256 << 20,
        bar2: 0x44_0000_0000,
        bar2_size: 32 << 20,
    });
    assert_eq!(
        node.gpus.add(Gpu {
            card: CardInfo {
                valid: 0,
                pci_info: PciInfo {
                    domain: 0,
                    bus: 7,
                    slot: 0,
                    function: 0,
                    vendor_id: 0x10de,
                    device_id: 0x2504,
                },
                gpu_id,
                interrupt_line: 16,
                reg_address: 0xf600_0000,
                reg_size: 16 << 20,
                fb_address: 0x40_0000_0000,
                fb_size: 256 << 20,
                minor_number: 0,
                dev_name: [0; 10],
            },
            extra: 0,
            excluded: false,
            attached: None,
            facts: Some(facts),
            opens: 0,
        }),
        Ok(0)
    );
    assert_eq!(node.gpu_open(0), Ok(()));

    let caller = Caller {
        owner: 1,
        pid: 1,
        admin: false,
        gpu_access: 1,
        pinned: false,
    };
    let mut os = MockOs {
        sem: [0u8; 4096],
        sysmem_allocs: 0,
        next_tok: 100,
    };
    let mut eng = MockEngine::default();

    let alloc = |node: &mut ControlNode<8, 32>,
                 os: &mut MockOs,
                 eng: &mut MockEngine,
                 parent: u32,
                 handle: u32,
                 class: u32,
                 p: &mut [u8]|
     -> u32 {
        let mut top = [0u8; 0x30];
        top[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
        top[4..8].copy_from_slice(&parent.to_le_bytes());
        top[8..12].copy_from_slice(&handle.to_le_bytes());
        top[12..16].copy_from_slice(&class.to_le_bytes());
        if !p.is_empty() {
            top[16..24].copy_from_slice(&0x7ffe_1000u64.to_le_bytes());
        }
        let call = Call {
            caller,
            escape: escape::RM_ALLOC,
            control_node: true,
        };
        let mut writes = UserWrites::default();
        assert_eq!(
            node.execute_full(os, eng, &call, &mut top, p, &mut [], &mut writes),
            0
        );
        u32::from_le_bytes(top[40..44].try_into().unwrap())
    };

    assert_eq!(
        alloc(
            &mut node,
            &mut os,
            &mut eng,
            0,
            0xc1d0_0001,
            0x0000,
            &mut []
        ),
        0
    );
    let mut dev_p = [0u8; 0x38];
    assert_eq!(
        alloc(
            &mut node,
            &mut os,
            &mut eng,
            0xc1d0_0001,
            0x0001_0001,
            0x0080,
            &mut dev_p
        ),
        0
    );
    let mut sub_p = [0u8; 4];
    assert_eq!(
        alloc(
            &mut node,
            &mut os,
            &mut eng,
            0x0001_0001,
            0x0002_0001,
            0x2080,
            &mut sub_p
        ),
        0
    );

    // Record device-default SplitVAS PDB + allocate a 0x90f1 index=3 DeviceDefault handle.
    let dev_pdb = 0x3_0000_0000u64;
    assert_eq!(
        node.classes.set_device_default_directory(
            0xc1d0_0001,
            0x0001_0001,
            Some(PageDir {
                address: dev_pdb,
                entries: 512,
                sysmem: false,
            })
        ),
        status::OK
    );
    let mut vas_p = [0u8; 56];
    vas_p[0..4].copy_from_slice(&3u32.to_le_bytes()); // index 3 = DeviceDefault
    assert_eq!(
        alloc(
            &mut node,
            &mut os,
            &mut eng,
            0x0001_0001,
            0x0090_f101,
            0x90f1,
            &mut vas_p
        ),
        0
    );

    // Allocate VRAM with PHYSICALITY_NONCONTIGUOUS (1) + BLOCK_LINEAR (attr bit 17 = 0x2_0000).
    let mut vid_p = [0u8; 128];
    vid_p[0..4].copy_from_slice(&0x1234u32.to_le_bytes());
    vid_p[24..28].copy_from_slice(&((1u32 << 27) | 0x2_0000).to_le_bytes());
    vid_p[64..72].copy_from_slice(&(0x20_0000u64).to_le_bytes());
    assert_eq!(
        alloc(
            &mut node,
            &mut os,
            &mut eng,
            0x0001_0001,
            0x0040_0001,
            0x0040,
            &mut vid_p
        ),
        0
    );
    assert_eq!(u32::from_le_bytes(vid_p[32..36].try_into().unwrap()), 0x06);

    // Fixed 0x50a0 virtual allocation inside [0x1_0000_0000 .. 0x1_1fff_ffff] MUST be refused.
    let mut fixed_bad = [0u8; 128];
    fixed_bad[0..4].copy_from_slice(&0x1234u32.to_le_bytes());
    fixed_bad[8..12].copy_from_slice(&(0x8_0000u32 | 0x10u32 | 0x400u32).to_le_bytes());
    fixed_bad[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
    fixed_bad[80..88].copy_from_slice(&0x1_0010_0000u64.to_le_bytes());
    fixed_bad[108..112].copy_from_slice(&0x0090_f101u32.to_le_bytes());
    assert_eq!(
        alloc(
            &mut node,
            &mut os,
            &mut eng,
            0x0001_0001,
            0x0050_0000,
            0x50a0,
            &mut fixed_bad
        ),
        status::INVALID_PARAMETER.0
    );

    // Non-fixed 0x50a0 virtual allocation skips [0x1_0000_0000 .. 0x1_1fff_ffff] -> lands at 0x1_2000_0000!
    let mut virt_p = [0u8; 128];
    virt_p[0..4].copy_from_slice(&0x1234u32.to_le_bytes());
    virt_p[8..12].copy_from_slice(&(0x8_0000u32 | 0x400u32).to_le_bytes());
    virt_p[24..28].copy_from_slice(&(2u32 << 23).to_le_bytes());
    virt_p[64..72].copy_from_slice(&0x40_0000u64.to_le_bytes());
    virt_p[108..112].copy_from_slice(&0x0090_f101u32.to_le_bytes());
    assert_eq!(
        alloc(
            &mut node,
            &mut os,
            &mut eng,
            0x0001_0001,
            0x0050_0001,
            0x50a0,
            &mut virt_p
        ),
        0
    );
    let virt_base = u64::from_le_bytes(virt_p[80..88].try_into().unwrap());
    assert!(
        virt_base >= 0x1_2000_0000,
        "client VA 0x{virt_base:x} collided with SplitVAS server region"
    );

    // 0x57 NV_ESC_RM_MAP_MEMORY_DMA with NVOS46_FLAGS_DMA_OFFSET_FIXED (0x8000) + pte_adjust (0x200).
    let mut dma_top = [0u8; 64];
    dma_top[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    dma_top[4..8].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    dma_top[8..12].copy_from_slice(&0x0050_0001u32.to_le_bytes());
    dma_top[12..16].copy_from_slice(&0x0040_0001u32.to_le_bytes());
    dma_top[0x10..0x18].copy_from_slice(&0x1200u64.to_le_bytes()); // offset (pte_adjust=0x200)
    dma_top[0x18..0x20].copy_from_slice(&0x2_0000u64.to_le_bytes());
    dma_top[0x20..0x24].copy_from_slice(&(0x8000u32 | 1u32).to_le_bytes()); // FIXED | RO
    let target_va = virt_base + 0x1_0200;
    dma_top[0x30..0x38].copy_from_slice(&target_va.to_le_bytes());
    let mut writes = UserWrites::default();
    assert_eq!(
        node.execute_full(
            &mut os,
            &mut eng,
            &Call {
                caller,
                escape: 0x57,
                control_node: true
            },
            &mut dma_top,
            &mut [],
            &mut [],
            &mut writes,
        ),
        0
    );
    assert_eq!(
        u32::from_le_bytes(dma_top[0x38..0x3c].try_into().unwrap()),
        0
    );
    assert_eq!(
        u64::from_le_bytes(dma_top[0x30..0x38].try_into().unwrap()),
        target_va
    );
    assert_eq!(eng.vram_maps.len(), 1);
    let (pdb, m_va, _, m_len, m_kind, m_ro, _) = eng.vram_maps[0];
    assert_eq!(pdb, dev_pdb);
    assert_eq!(m_va, virt_base + 0x1_0000);
    assert_eq!(m_len, 0x2_0200);
    assert_eq!(m_kind, 0x06);
    assert!(m_ro);

    // Async NV_MEMORY_MAPPER (0x00fe): unmet SEMAPHORE_WAIT queues without poisoning `b_error`
    // and completes queued MAP + SEMAPHORE_SIGNAL once GPU writes the semaphore slot.
    let mut sys_p = [0u8; 128];
    sys_p[0..4].copy_from_slice(&0x1234u32.to_le_bytes());
    sys_p[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes());
    sys_p[64..72].copy_from_slice(&4096u64.to_le_bytes());
    assert_eq!(
        alloc(
            &mut node,
            &mut os,
            &mut eng,
            0x0001_0001,
            0x003e_0001,
            0x003e,
            &mut sys_p
        ),
        0
    );

    let mut da_p = [0u8; 16];
    da_p[0..4].copy_from_slice(&0x003e_0001u32.to_le_bytes());
    assert_eq!(
        alloc(
            &mut node,
            &mut os,
            &mut eng,
            0x0002_0001,
            0x00da_0002,
            0x00da,
            &mut da_p
        ),
        0
    );

    let mut fe_p = [0u8; 24];
    fe_p[0..4].copy_from_slice(&0x00da_0002u32.to_le_bytes());
    fe_p[4..8].copy_from_slice(&64u32.to_le_bytes());
    fe_p[8..12].copy_from_slice(&0x003e_0001u32.to_le_bytes());
    assert_eq!(
        alloc(
            &mut node,
            &mut os,
            &mut eng,
            0x0002_0001,
            0x00fe_0002,
            0x00fe,
            &mut fe_p
        ),
        0
    );

    let mut sub = std::vec![0u8; 229392];
    sub[0..4].copy_from_slice(&4u32.to_le_bytes());
    // op 0: NOP (0)
    // op 1: SEMAPHORE_WAIT slot 0 >= 42 (not signalled yet!)
    let o1 = 8 + 56;
    sub[o1..o1 + 4].copy_from_slice(&3u32.to_le_bytes());
    sub[o1 + 16..o1 + 24].copy_from_slice(&42u64.to_le_bytes());
    // op 2: MAP virt_base + 0x20_0000 -> 0x0040_0001
    let o2 = 8 + 2 * 56;
    sub[o2..o2 + 4].copy_from_slice(&1u32.to_le_bytes());
    sub[o2 + 8..o2 + 12].copy_from_slice(&0x0050_0001u32.to_le_bytes());
    sub[o2 + 16..o2 + 24].copy_from_slice(&0x20_0000u64.to_le_bytes());
    sub[o2 + 24..o2 + 28].copy_from_slice(&0x0040_0001u32.to_le_bytes());
    sub[o2 + 40..o2 + 48].copy_from_slice(&0x10_0000u64.to_le_bytes());
    // op 3: SEMAPHORE_SIGNAL slot 1 = 99
    let o3 = 8 + 3 * 56;
    sub[o3..o3 + 4].copy_from_slice(&4u32.to_le_bytes());
    sub[o3 + 8..o3 + 12].copy_from_slice(&1u32.to_le_bytes());
    sub[o3 + 16..o3 + 24].copy_from_slice(&99u64.to_le_bytes());

    let mut ctop = [0u8; 0x20];
    ctop[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    ctop[4..8].copy_from_slice(&0x00fe_0002u32.to_le_bytes());
    ctop[8..12].copy_from_slice(&0x00fe_0101u32.to_le_bytes());
    ctop[16..24].copy_from_slice(&0x7ffe_2000u64.to_le_bytes());
    ctop[24..28].copy_from_slice(&(sub.len() as u32).to_le_bytes());
    assert_eq!(
        node.execute_full(
            &mut os,
            &mut eng,
            &Call {
                caller,
                escape: escape::RM_CONTROL,
                control_node: true
            },
            &mut ctop,
            &mut sub,
            &mut [],
            &mut writes,
        ),
        0
    );
    assert_eq!(
        u32::from_le_bytes(ctop[28..32].try_into().unwrap()),
        status::OK.0
    );
    assert_eq!(
        u32::from_le_bytes(sub[0x38008..0x3800c].try_into().unwrap()),
        4
    );
    assert!(node.has_pending_memory_mappers());
    assert_eq!(eng.vram_maps.len(), 1); // Deferred until GPU signals slot 0.

    // Draining before semaphore signal leaves ops pending and still does not fault.
    assert!(node.drain_memory_mappers(&mut os, &mut eng));
    assert_eq!(eng.vram_maps.len(), 1);

    // GPU signals semaphore slot 0 = 42 -> drain completes MAP + SEMAPHORE_SIGNAL.
    os.sem[0..8].copy_from_slice(&42u64.to_le_bytes());
    assert!(!node.drain_memory_mappers(&mut os, &mut eng));
    assert!(!node.has_pending_memory_mappers());
    assert_eq!(eng.vram_maps.len(), 2);
    assert_eq!(eng.vram_maps[1].1, virt_base + 0x20_0000);
    assert_eq!(eng.vram_maps[1].4, 0x06);
    assert_eq!(u64::from_le_bytes(os.sem[32..40].try_into().unwrap()), 99);

    // 3. NV01_MEMORY_VIRTUAL (0x70) dynamic VA allocation never collides across handles
    // sharing low 16 bits (`0xbeee_90c0` vs `0xbeea_90c0`), and `0x58` (`sz=0`) unmaps exact size.
    let mut virt70_p = [0u8; 24];
    assert_eq!(
        alloc(
            &mut node,
            &mut os,
            &mut eng,
            0x0001_0001,
            0xbeef_0202,
            0x0070,
            &mut virt70_p
        ),
        0
    );
    let mut sys_a = [0u8; 128];
    sys_a[0..4].copy_from_slice(&0x1234u32.to_le_bytes());
    sys_a[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes());
    sys_a[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
    assert_eq!(
        alloc(
            &mut node,
            &mut os,
            &mut eng,
            0x0001_0001,
            0xbeee_90c0,
            0x003e,
            &mut sys_a
        ),
        0
    );
    let mut sys_b = [0u8; 128];
    sys_b[0..4].copy_from_slice(&0x1234u32.to_le_bytes());
    sys_b[24..28].copy_from_slice(&(1u32 << 25).to_le_bytes());
    sys_b[64..72].copy_from_slice(&0x1_0000u64.to_le_bytes());
    assert_eq!(
        alloc(
            &mut node,
            &mut os,
            &mut eng,
            0x0001_0001,
            0xbeea_90c0,
            0x003e,
            &mut sys_b
        ),
        0
    );

    let mut map_a = [0u8; 64];
    map_a[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    map_a[4..8].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    map_a[8..12].copy_from_slice(&0xbeef_0202u32.to_le_bytes());
    map_a[12..16].copy_from_slice(&0xbeee_90c0u32.to_le_bytes());
    map_a[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
    assert_eq!(
        node.execute_full(
            &mut os,
            &mut eng,
            &Call {
                caller,
                escape: 0x57,
                control_node: true
            },
            &mut map_a,
            &mut [],
            &mut [],
            &mut writes,
        ),
        0
    );
    let va_a = u64::from_le_bytes(map_a[0x30..0x38].try_into().unwrap());

    let mut map_b = [0u8; 64];
    map_b[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    map_b[4..8].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    map_b[8..12].copy_from_slice(&0xbeef_0202u32.to_le_bytes());
    map_b[12..16].copy_from_slice(&0xbeea_90c0u32.to_le_bytes());
    map_b[0x18..0x20].copy_from_slice(&0x1_0000u64.to_le_bytes());
    assert_eq!(
        node.execute_full(
            &mut os,
            &mut eng,
            &Call {
                caller,
                escape: 0x57,
                control_node: true
            },
            &mut map_b,
            &mut [],
            &mut [],
            &mut writes,
        ),
        0
    );
    let va_b = u64::from_le_bytes(map_b[0x30..0x38].try_into().unwrap());
    assert_ne!(
        va_a, va_b,
        "0x70 dynamic mappings must not collide on low 16 bits"
    );

    let mut unmap_a = [0u8; 48];
    unmap_a[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    unmap_a[4..8].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    unmap_a[8..12].copy_from_slice(&0xbeef_0202u32.to_le_bytes());
    unmap_a[0x18..0x20].copy_from_slice(&va_a.to_le_bytes());
    assert_eq!(
        node.execute_full(
            &mut os,
            &mut eng,
            &Call {
                caller,
                escape: 0x58,
                control_node: true
            },
            &mut unmap_a,
            &mut [],
            &mut [],
            &mut writes,
        ),
        0
    );
    assert_eq!(eng.unmaps.last().copied(), Some((dev_pdb, va_a, 0x1_0000)));

    // 4. Page-aligned in_va with unaligned mem_offset (`pte_adjust = 0x400`) maps at
    // `in_va & !0xfff` (not `in_va - 0x1000`) and returns `in_va + 0x400`.
    let mut map_adj = [0u8; 64];
    map_adj[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    map_adj[4..8].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    map_adj[8..12].copy_from_slice(&0x0050_0001u32.to_le_bytes());
    map_adj[12..16].copy_from_slice(&0x0040_0001u32.to_le_bytes());
    map_adj[0x10..0x18].copy_from_slice(&0x400u64.to_le_bytes());
    map_adj[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes());
    map_adj[0x20..0x24].copy_from_slice(&0x8000u32.to_le_bytes());
    let aligned_in = virt_base + 0x4_0000;
    map_adj[0x30..0x38].copy_from_slice(&aligned_in.to_le_bytes());
    assert_eq!(
        node.execute_full(
            &mut os,
            &mut eng,
            &Call {
                caller,
                escape: 0x57,
                control_node: true
            },
            &mut map_adj,
            &mut [],
            &mut [],
            &mut writes,
        ),
        0
    );
    assert_eq!(
        u64::from_le_bytes(map_adj[0x30..0x38].try_into().unwrap()),
        aligned_in + 0x400
    );
    assert_eq!(eng.vram_maps.last().unwrap().1, aligned_in);

    // 5. DUP_OBJECT transfers backing ownership when the original handle is freed first.
    let allocs_before = os.sysmem_allocs;
    let mut dup_top = [0u8; 0x1c];
    dup_top[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    dup_top[4..8].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    dup_top[8..12].copy_from_slice(&0xbeee_90c1u32.to_le_bytes());
    dup_top[12..16].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    dup_top[16..20].copy_from_slice(&0xbeee_90c0u32.to_le_bytes());
    assert_eq!(
        node.execute_full(
            &mut os,
            &mut eng,
            &Call {
                caller,
                escape: escape::RM_DUP_OBJECT,
                control_node: true
            },
            &mut dup_top,
            &mut [],
            &mut [],
            &mut writes,
        ),
        0
    );
    let mut free_orig = [0u8; 0x10];
    free_orig[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    free_orig[4..8].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    free_orig[8..12].copy_from_slice(&0xbeee_90c0u32.to_le_bytes());
    assert_eq!(
        node.execute_full(
            &mut os,
            &mut eng,
            &Call {
                caller,
                escape: escape::RM_FREE,
                control_node: true
            },
            &mut free_orig,
            &mut [],
            &mut [],
            &mut writes,
        ),
        0
    );
    assert_eq!(
        os.sysmem_allocs, allocs_before,
        "backing freed while duped handle still live"
    );
    let mut free_dup = [0u8; 0x10];
    free_dup[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
    free_dup[4..8].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    free_dup[8..12].copy_from_slice(&0xbeee_90c1u32.to_le_bytes());
    assert_eq!(
        node.execute_full(
            &mut os,
            &mut eng,
            &Call {
                caller,
                escape: escape::RM_FREE,
                control_node: true
            },
            &mut free_dup,
            &mut [],
            &mut [],
            &mut writes,
        ),
        0
    );
    assert_eq!(os.sysmem_allocs, allocs_before - 1);
}
