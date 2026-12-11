//! GpuTable uploads exactly the changed records, in runs, and survives growth.

use gpu::{BufferUsage, Device, DeviceDesc, QueueKind};
use render_core::GpuTable;

fn device() -> Device {
    Device::new(&DeviceDesc { label: "table test".into(), ..Default::default() }).expect("a GPU")
}

fn upload_and_read(device: &Device, table: &mut GpuTable<[u32; 2]>) -> Vec<[u32; 2]> {
    table.reserve(device).unwrap();
    let mut enc = device.encoder("upload");
    table.upload(&mut enc).unwrap();
    let s = device.submit(QueueKind::Graphics, enc);
    device.wait(&s).unwrap();
    table.commit();
    let bytes = device.read_buffer(table.buffer(), 0, (table.len() * 8) as u64).unwrap();
    bytemuck::cast_slice(&bytes).to_vec()
}

#[test]
fn only_changed_records_upload_and_growth_keeps_them() {
    let device = device();
    let mut t = GpuTable::<[u32; 2]>::new(&device, "test table", 4, BufferUsage::COPY_SRC).unwrap();
    for i in 0..4 {
        t.set(i, [i, i * 10]);
    }
    assert_eq!(t.dirty_runs(), vec![0..4]);
    assert_eq!(upload_and_read(&device, &mut t), vec![[0, 0], [1, 10], [2, 20], [3, 30]]);
    assert!(!t.needs_upload() && t.dirty_runs().is_empty());

    // An upload that was never recorded (a culled pass) keeps its changes.
    t.set(3, [33, 33]);
    t.commit();
    assert_eq!(t.dirty_runs(), vec![3..4], "nothing recorded: still dirty");

    // A later graph pass can abort after recording this upload. A new frame must
    // retain its dirty records even if it submits other work but culls this upload.
    {
        let mut abandoned = device.encoder("abandoned table update");
        t.upload(&mut abandoned).unwrap();
    }
    t.begin_frame();
    t.commit();
    assert_eq!(t.dirty_runs(), vec![3..4], "abandoned recording is not a submission");
    assert_eq!(upload_and_read(&device, &mut t)[3], [33, 33]);
    t.set(3, [3, 30]);
    assert_eq!(upload_and_read(&device, &mut t)[3], [3, 30]);

    // Two separate changes make two runs.
    t.set(0, [7, 7]);
    t.set(2, [9, 9]);
    assert_eq!(t.dirty_runs(), vec![0..1, 2..3]);
    assert_eq!(upload_and_read(&device, &mut t), vec![[7, 7], [1, 10], [9, 9], [3, 30]]);

    // Growing past capacity replaces the buffer and re-uploads everything.
    let g = t.generation();
    t.set(130, [130, 1300]);
    t.clear(1);
    assert!(t.reserve(&device).unwrap());
    assert_ne!(t.generation(), g);
    assert_eq!(t.dirty_runs(), vec![0..131]);
    let all = upload_and_read(&device, &mut t);
    assert_eq!(all.len(), 131);
    assert_eq!((all[0], all[1], all[2], all[64], all[130]), ([7, 7], [0, 0], [9, 9], [0, 0], [130, 1300]));
    assert!(!t.reserve(&device).unwrap(), "no growth needed");
}
