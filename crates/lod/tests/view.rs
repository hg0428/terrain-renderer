use glam::{DQuat, DVec3};
use lod::{PerspectiveView, Sphere, max_projected_error};

fn view(camera: DVec3, rotation: DQuat) -> PerspectiveView {
    PerspectiveView::new(
        camera,
        rotation,
        std::f64::consts::FRAC_PI_2,
        (1920, 1080),
        0.5,
    )
    .unwrap()
}

#[test]
fn near_view_drives_refinement_even_when_there_is_a_distant_view() {
    let offset = DVec3::splat(1.0e12);
    let distant = view(offset + DVec3::Z * 90.0, DQuat::IDENTITY);
    let near = view(offset, DQuat::IDENTITY);
    let hidden = view(offset, DQuat::from_rotation_y(std::f64::consts::PI));
    let tile = Sphere::new(offset - DVec3::Z * 10.0, 1.0).unwrap();
    let error = max_projected_error(&[distant, near, hidden], tile, 0.25).unwrap();
    assert!((error - 15.0).abs() < 1e-12);
    assert_eq!(
        max_projected_error(&[hidden, near, distant], tile, 0.25),
        Some(error)
    );
    assert_eq!(max_projected_error(&[hidden], tile, 0.25), None);
}

#[test]
fn frustum_intersection_and_near_plane_are_applied_to_whole_bounds() {
    let view = view(DVec3::ZERO, DQuat::IDENTITY);
    assert!(
        view.pixel_scale(Sphere::new(DVec3::new(0.0, 14.0, -10.0), 1.0).unwrap())
            .is_none()
    );
    assert!(
        view.pixel_scale(Sphere::new(DVec3::new(0.0, 11.0, -10.0), 1.0).unwrap())
            .is_some()
    );
    let touching = view
        .pixel_scale(Sphere::new(DVec3::ZERO, 1.0).unwrap())
        .unwrap();
    assert!((touching - 1080.0).abs() < 1e-12);
    assert!(
        view.pixel_scale(Sphere::new(DVec3::new(0.0, 0.0, -0.2), 0.1).unwrap())
            .is_none()
    );
}
