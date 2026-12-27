use std::{
    sync::{Arc, LazyLock, mpsc},
    thread,
};

use worse_core::cvar::*;

type TestResult = Result<(), CVarError>;

#[test]
fn startup_overrides_are_committed_and_frozen_together() -> TestResult {
    let mut vars = CVarRegistry::new();
    let validation = vars.register(CVarDesc::new("rhi.validation", false).flags(CVarFlags::STARTUP_ONLY))?;
    vars.set_str_from("rhi.validation", "0", CVarSource::Project)?;
    vars.set_str_from("rhi.validation", "true", CVarSource::CommandLine)?;
    let info = vars.info("rhi.validation")?;
    assert_eq!(info.source, CVarSource::Default);
    assert_eq!(info.pending_source, Some(CVarSource::CommandLine));
    assert!(!validation.get());

    let initial = vars.finish_startup()?;
    assert!(initial.get(&validation));
    assert_eq!(vars.info("rhi.validation")?.source, CVarSource::CommandLine);
    assert_eq!(validation.pending(), None);
    assert!(matches!(validation.set(false), Err(CVarError::StartupOnly(_))));
    assert!(matches!(vars.reset("rhi.validation"), Err(CVarError::StartupOnly(_))));
    assert!(matches!(
        vars.set_str("rhi.validation", "0"),
        Err(CVarError::StartupOnly(_))
    ));
    assert!(matches!(vars.finish_startup(), Err(CVarError::StartupFinished)));
    assert!(!vars.begin_frame().changed(&validation));
    Ok(())
}

#[test]
fn first_frame_also_closes_startup_for_retained_handles() -> TestResult {
    let mut vars = CVarRegistry::new();
    let count = vars.register(
        CVarDesc::new("frames", 2_u32)
            .range(1, 4)
            .flags(CVarFlags::STARTUP_ONLY),
    )?;
    let retained = vars.find::<u32>("frames")?;
    vars.set_str("frames", "4")?;
    assert!(matches!(vars.set_str("frames", "-1"), Err(CVarError::InvalidValue(_))));
    assert_eq!(vars.begin_frame().snapshot().get(&count), 4);
    assert!(matches!(retained.reset(), Err(CVarError::StartupOnly(_))));
    assert!(matches!(count.set(1), Err(CVarError::StartupOnly(_))));
    assert!(matches!(vars.finish_startup(), Err(CVarError::StartupFinished)));
    assert_eq!(count.pending(), None);
    Ok(())
}

#[test]
fn static_and_dynamic_handles_share_exactly_one_slot() -> TestResult {
    static EXPOSURE: StaticCVar<f32> = StaticCVar::new("r.exposure", 1.0)
        .range(0.0, 10.0)
        .description("Exposure multiplier")
        .flags(CVarFlags::ARCHIVE);

    let mut vars = CVarRegistry::new();
    assert!(matches!(EXPOSURE.try_handle(), Err(CVarError::NotRegistered(_))));
    vars.register_static(&EXPOSURE)?;
    let by_name = vars.find::<f32>("r.exposure")?;
    let info = vars.info(by_name.name())?;
    assert_eq!(info.value.kind(), CVarKind::F32);
    assert_eq!(info.description, "Exposure multiplier");
    assert_eq!(info.range, Some(&(CVarValue::F32(0.0), CVarValue::F32(10.0))));
    assert!(info.flags.contains(CVarFlags::ARCHIVE));
    assert_eq!(by_name.default_value(), 1.0);

    EXPOSURE.set(3.5)?;
    assert_eq!(by_name.pending(), Some(3.5));
    by_name.set(2.0)?;
    assert_eq!(EXPOSURE.get(), 1.0);
    let frame = vars.begin_frame();
    assert_eq!(frame.change(&EXPOSURE), Some(CVarChange { old: 1.0, new: 2.0 }));
    assert_eq!(frame.snapshot().get(&by_name), 2.0);

    let mut other = CVarRegistry::new();
    assert!(matches!(
        other.register_static(&EXPOSURE),
        Err(CVarError::AlreadyBound(_))
    ));
    let local = other.register(EXPOSURE.descriptor())?;
    assert_eq!(other.snapshot().get(&local), 1.0);
    assert_eq!(EXPOSURE.get(), 2.0);
    Ok(())
}

#[test]
fn invalid_registration_does_not_reserve_a_name_or_bind_a_static() -> TestResult {
    static COUNT: StaticCVar<u32> = StaticCVar::new("frames", 2);
    let mut vars = CVarRegistry::new();
    for name in ["", "a.", ".b", "a..b", "a b"] {
        assert!(matches!(
            vars.register(CVarDesc::new(name, 1)),
            Err(CVarError::InvalidName(_))
        ));
    }
    assert!(matches!(
        vars.register(CVarDesc::new("frames", 0).range(1, 4)),
        Err(CVarError::OutOfRange(_))
    ));
    assert!(matches!(
        vars.register(CVarDesc::new("frames", 2).range(4, 1)),
        Err(CVarError::InvalidRange(_))
    ));
    assert!(matches!(
        vars.register(CVarDesc::new("frames", f32::NAN)),
        Err(CVarError::InvalidValue(_))
    ));
    assert!(matches!(
        vars.register(CVarDesc::new("frames", 0.0_f32).range(0.0, f32::INFINITY)),
        Err(CVarError::InvalidRange(_))
    ));
    vars.register(CVarDesc::new("frames", 1_u32))?;
    assert!(matches!(vars.register_static(&COUNT), Err(CVarError::DuplicateName(_))));
    assert!(COUNT.try_handle().is_err());
    assert!(matches!(vars.find::<i32>("frames"), Err(CVarError::TypeMismatch(_))));
    assert!(matches!(vars.set_str("missing", "1"), Err(CVarError::NotFound(_))));
    assert_eq!(vars.list_prefix("").len(), 1);
    Ok(())
}

#[test]
fn last_valid_write_wins_across_all_input_paths() -> TestResult {
    let mut vars = CVarRegistry::new();
    let exposure = vars.register(CVarDesc::new("exposure", 0.5_f32).range(0.0, 1.0))?;
    exposure.set(0.0)?;
    vars.set_value("exposure", CVarValue::F32(0.75))?;
    vars.set_str("exposure", " 1.0 ")?;

    assert!(matches!(exposure.set(f32::NAN), Err(CVarError::InvalidValue(_))));
    assert!(matches!(
        vars.set_str("exposure", "-inf"),
        Err(CVarError::InvalidValue(_))
    ));
    assert!(matches!(
        vars.set_str("exposure", "bad"),
        Err(CVarError::InvalidValue(_))
    ));
    assert!(matches!(
        vars.set_value("exposure", CVarValue::I32(1)),
        Err(CVarError::TypeMismatch(_))
    ));
    assert!(matches!(exposure.set(1.1), Err(CVarError::OutOfRange(_))));
    assert!(matches!(vars.set_str("exposure", "-1"), Err(CVarError::OutOfRange(_))));
    assert_eq!(vars.info("exposure")?.pending, Some(CVarValue::F32(1.0)));
    assert_eq!(vars.get_value("exposure")?, CVarValue::F32(0.5));
    assert_eq!(
        vars.begin_frame().change(&exposure),
        Some(CVarChange { old: 0.5, new: 1.0 })
    );
    assert_eq!(exposure.pending(), None);
    Ok(())
}

#[test]
fn resets_and_equal_writes_do_not_emit_spurious_changes() -> TestResult {
    let mut vars = CVarRegistry::new();
    let limit = vars.register(CVarDesc::new("sys.limit", -1_i32))?;
    vars.set_str("sys.limit", "60")?;
    let first = vars.begin_frame();
    assert!(first.changed(&limit));
    assert_eq!(limit.get(), 60);
    limit.set(30)?;
    limit.set(60)?;
    assert!(!vars.begin_frame().changed(&limit));
    vars.reset("sys.limit")?;
    assert_eq!(limit.get(), 60);
    assert_eq!(limit.pending(), Some(-1));
    let reset = vars.begin_frame();
    assert_eq!(reset.change(&limit), Some(CVarChange { old: 60, new: -1 }));
    assert_eq!(vars.info("sys.limit")?.source, CVarSource::Default);
    assert_eq!(first.change(&limit), Some(CVarChange { old: -1, new: 60 }));
    limit.reset()?;
    assert!(!vars.begin_frame().changed(&limit));
    assert_eq!(vars.begin_frame().change(&limit), None);
    Ok(())
}

#[test]
fn signed_zero_transitions_match_the_published_snapshot() -> TestResult {
    let mut vars = CVarRegistry::new();
    let bias = vars.register(CVarDesc::new("bias", 0.0_f32))?;
    let initial = vars.finish_startup()?;

    vars.set_str("bias", "-0.0")?;
    let negative = vars.begin_frame();
    assert!(negative.changed(&bias));
    let change = negative.change(&bias).unwrap();
    assert_eq!(change.old.to_bits(), initial.get(&bias).to_bits());
    assert_eq!(change.new.to_bits(), (-0.0_f32).to_bits());
    assert_eq!(negative.snapshot().get(&bias).to_bits(), change.new.to_bits());

    bias.set(-0.0)?;
    assert!(!vars.begin_frame().changed(&bias));
    bias.reset()?;
    let reset = vars.begin_frame().change(&bias).unwrap();
    assert_eq!(reset.old.to_bits(), (-0.0_f32).to_bits());
    assert_eq!(reset.new.to_bits(), 0.0_f32.to_bits());
    Ok(())
}

#[test]
fn only_the_owner_can_write_a_read_only_variable() -> TestResult {
    let mut vars = CVarRegistry::new();
    let owner = vars.register(CVarDesc::new("stats.fps", 0_u32).flags(CVarFlags::READ_ONLY))?;
    let client = vars.find::<u32>("stats.fps")?;
    owner.clone().set(90)?;
    assert!(matches!(client.set(120), Err(CVarError::ReadOnly(_))));
    assert!(matches!(client.reset(), Err(CVarError::ReadOnly(_))));
    assert!(matches!(vars.set_str("stats.fps", "121"), Err(CVarError::ReadOnly(_))));
    assert!(matches!(
        vars.set_value("stats.fps", CVarValue::U32(1)),
        Err(CVarError::ReadOnly(_))
    ));
    assert!(matches!(vars.reset("stats.fps"), Err(CVarError::ReadOnly(_))));
    assert_eq!(vars.begin_frame().snapshot().get(&client), 90);
    Ok(())
}

#[test]
fn read_only_static_keeps_write_access_on_the_registration_handle() -> TestResult {
    static FPS: StaticCVar<u32> = StaticCVar::new("stats.fps", 0).flags(CVarFlags::READ_ONLY);
    let mut vars = CVarRegistry::new();
    let owner = vars.register_static(&FPS)?;
    let found = vars.find::<u32>("stats.fps")?;
    vars.finish_startup()?;

    owner.set(60)?;
    assert!(matches!(FPS.set(99), Err(CVarError::ReadOnly(_))));
    assert!(matches!(FPS.try_handle()?.reset(), Err(CVarError::ReadOnly(_))));
    assert!(matches!(found.set(99), Err(CVarError::ReadOnly(_))));
    assert!(matches!(found.reset(), Err(CVarError::ReadOnly(_))));
    assert_eq!(FPS.pending(), Some(60));
    assert_eq!(vars.begin_frame().snapshot().get(&FPS), 60);
    assert_eq!(found.get(), 60);

    owner.reset()?;
    assert_eq!(vars.begin_frame().snapshot().get(&found), 0);
    Ok(())
}

#[test]
fn visible_names_are_sorted_and_hidden_names_remain_addressable() -> TestResult {
    let mut vars = CVarRegistry::new();
    for index in [2, 1, 3] {
        vars.register(CVarDesc::new(format!("r.light.{index}"), true))?;
    }
    vars.register(CVarDesc::new("r.hidden", false).flags(CVarFlags::HIDDEN))?;
    vars.register(CVarDesc::new("sys.debug", false))?;
    let names: Vec<_> = vars.list_prefix("r.").into_iter().map(|v| v.name).collect();
    assert_eq!(names, ["r.light.1", "r.light.2", "r.light.3"]);
    assert_eq!(vars.list_prefix("").len(), 4);
    assert!(vars.info("r.hidden")?.flags.contains(CVarFlags::HIDDEN));
    Ok(())
}

#[test]
fn string_storage_preserves_contents_and_old_snapshots() -> TestResult {
    static FILTER: LazyLock<StaticCVar<String>> = LazyLock::new(|| StaticCVar::new("log.filter", "info".to_owned()));
    let mut vars = CVarRegistry::new();
    let text = vars.register_static(&FILTER)?;
    let shared = vars.register(CVarDesc::new("title", Arc::<str>::from("hello")))?;
    let initial = vars.finish_startup()?;
    vars.set_str("log.filter", "  warn,worse=debug  ")?;
    vars.set_str("title", "测试")?;
    let frame = vars.begin_frame();
    assert_eq!(initial.get(&text), "info");
    assert_eq!(frame.snapshot().get(&text), "  warn,worse=debug  ");
    assert_eq!(&*shared.get(), "测试");
    assert_eq!(vars.get_value("title")?.to_string(), "测试");
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Fifo,
    Mailbox,
    Omitted,
}

impl CVarEnum for Mode {
    const VARIANTS: &'static [(&'static str, Self)] = &[("fifo", Self::Fifo), ("mailbox", Self::Mailbox)];
}

#[test]
fn enums_validate_names_and_exact_rust_types() -> TestResult {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Other {
        Fifo,
    }
    impl CVarEnum for Other {
        const VARIANTS: &'static [(&'static str, Self)] = &[("fifo", Self::Fifo)];
    }
    let mut vars = CVarRegistry::new();
    let mode = vars.register(CVarDesc::new("mode", Mode::Mailbox))?;
    assert_eq!(vars.info("mode")?.choices, ["fifo", "mailbox"]);
    assert!(matches!(vars.find::<Other>("mode"), Err(CVarError::TypeMismatch(_))));
    assert!(matches!(
        vars.set_value("mode", CVarValue::Enum("bogus")),
        Err(CVarError::InvalidValue(_))
    ));
    assert!(matches!(mode.set(Mode::Omitted), Err(CVarError::InvalidEnum(_))));
    vars.set_str("mode", "fifo")?;
    let frame = vars.begin_frame();
    assert_eq!(frame.snapshot().get(&mode), Mode::Fifo);
    assert_eq!(vars.get_value("mode")?.to_string(), "fifo");
    mode.set(Mode::Mailbox)?;
    assert_eq!(vars.begin_frame().snapshot().get(&mode), Mode::Mailbox);
    Ok(())
}

#[test]
fn ambiguous_enum_definitions_fail_registration() {
    #[derive(Copy, Clone, PartialEq, Eq)]
    enum Duplicate {
        One,
        Two,
    }
    impl CVarEnum for Duplicate {
        const VARIANTS: &'static [(&'static str, Self)] = &[("one", Self::One), ("one", Self::Two)];
    }
    let mut vars = CVarRegistry::new();
    assert!(matches!(
        vars.register(CVarDesc::new("mode", Duplicate::One)),
        Err(CVarError::InvalidEnum(_))
    ));
}

#[test]
fn colliding_indices_and_late_registration_cannot_alias_old_slots() -> TestResult {
    let mut vars = CVarRegistry::new();
    let mut other = CVarRegistry::new();
    let local = vars.register(CVarDesc::new("a", 10))?;
    let foreign = other.register(CVarDesc::new("b", false))?;
    local.set(11)?;
    let frame = vars.begin_frame();
    assert_eq!(frame.snapshot().try_get(&foreign), Err(CVarError::ForeignRegistry));
    assert!(!frame.changed(&foreign));
    assert_eq!(frame.change(&foreign), None);

    let late = vars.register(CVarDesc::new("late", true))?;
    assert!(matches!(
        frame.snapshot().try_get(&late),
        Err(CVarError::NotInSnapshot(_))
    ));
    assert_eq!(frame.snapshot().get(&local), 11);
    assert!(vars.snapshot().get(&late));
    Ok(())
}

#[test]
fn worker_can_keep_a_frame_while_the_owner_publishes_another() -> TestResult {
    let mut vars = CVarRegistry::new();
    let width = vars.register(CVarDesc::new("width", 720_u32))?;
    let height = vars.register(CVarDesc::new("height", 480_u32))?;
    let initial = vars.finish_startup()?;
    let (ready, wait_for_writes) = mpsc::channel();
    let (published, wait_for_frame) = mpsc::channel();
    let (w, h) = (width.clone(), height.clone());
    let worker = thread::spawn(move || {
        w.set(1280).unwrap();
        h.set(720).unwrap();
        ready.send(()).unwrap();
        wait_for_frame.recv().unwrap();
        assert_eq!((initial.get(&w), initial.get(&h)), (720, 480));
        assert_eq!((w.get(), h.get()), (1280, 720));
    });
    wait_for_writes.recv().unwrap();
    let frame = vars.begin_frame();
    published.send(()).unwrap();
    worker.join().unwrap();
    assert!(frame.changed(&width) && frame.changed(&height));
    assert_eq!(
        (frame.snapshot().get(&width), frame.snapshot().get(&height)),
        (1280, 720)
    );
    Ok(())
}
