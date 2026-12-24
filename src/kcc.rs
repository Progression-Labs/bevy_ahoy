use avian3d::character_controller::move_and_slide::MoveHitData;
use bevy_ecs::{
    intern::Interned,
    query::QueryData,
    schedule::ScheduleLabel,
    system::lifetimeless::{Read, Write},
};
use bevy_time::Stopwatch;
use core::fmt::Debug;
use core::time::Duration;
use tracing::warn;

use crate::{
    CharacterControllerDerivedProps, CharacterControllerOutput, CharacterControllerState,
    MantleOutput, MantleState, input::AccumulatedInput, prelude::*,
};

pub(super) fn plugin(schedule: Interned<dyn ScheduleLabel>) -> impl Fn(&mut App) {
    move |app: &mut App| {
        app.add_systems(schedule, run_kcc.in_set(AhoySystems::MoveCharacters))
            .add_systems(Update, spin_cams);
    }
}

#[derive(QueryData)]
#[query_data(mutable, derive(Debug))]
struct Ctx {
    entity: Entity,
    velocity: Write<LinearVelocity>,
    state: Write<CharacterControllerState>,
    derived: Read<CharacterControllerDerivedProps>,
    output: Write<CharacterControllerOutput>,
    transform: Write<Transform>,
    input: Write<AccumulatedInput>,
    cfg: Read<CharacterController>,
    water: Read<WaterState>,
    cam: Option<Read<CharacterControllerCamera>>,
    carried: Option<Write<Carried>>,
}

#[derive(QueryData)]
#[query_data(mutable, derive(Debug))]
struct ColliderComponents {
    lin_vel: Option<Read<LinearVelocity>>,
    ang_vel: Option<Read<AngularVelocity>>,
    com: Option<Read<ComputedCenterOfMass>>,
    pos: Read<Position>,
    rot: Read<Rotation>,
    friction: Option<Read<Friction>>,
    body: Read<ColliderOf>,
}

#[derive(QueryData)]
#[query_data(mutable, derive(Debug))]
struct RigidBodyComponents {
    friction: Option<Read<Friction>>,
}

fn run_kcc(
    mut kccs: Query<Ctx, Without<Frozen>>,
    cams: Query<&Transform, Without<CharacterController>>,
    time: Res<Time>,
    move_and_slides: MoveAndSlide,
    // TODO: allow this to be other KCCs
    colliders: Query<ColliderComponents, (Without<CharacterController>, Without<Sensor>)>,
    rigid_bodies: Query<RigidBodyComponents>,
    waters: Query<Entity, With<Water>>,
    // Per-environment on the multiworld avian branch: each character takes its own's.
    frictions: Query<&DefaultFriction, With<PhysicsEnvironment>>,
    environments: PhysicsEnvironmentLookup,
) {
    let mut colliders = colliders.transmute_lens_inner();
    let colliders = colliders.query();
    let mut waters = waters.transmute_lens_inner();
    let waters = waters.query();
    for mut ctx in &mut kccs {
        // In no environment: avian does not simulate it (and has said so), so neither do we.
        let Some(environment) = environments.environment_of(ctx.entity) else {
            continue;
        };
        let Ok(default_friction) = frictions.get(environment) else {
            continue;
        };
        // It moves and slides against its own environment's colliders, in its frame.
        let move_and_slide = move_and_slides.in_environment(environment);
        ctx.output.mantle = None;
        ctx.output.touching_entities.clear();
        ctx.state.last_ground.tick(time.delta());
        ctx.state.last_tac.tick(time.delta());
        ctx.state.last_step_up.tick(time.delta());
        ctx.state.last_step_down.tick(time.delta());
        ctx.state.last_wall_run.tick(time.delta());
        ctx.state.last_ledge_jump.tick(time.delta());

        depenetrate_character(&move_and_slide, &mut ctx);
        if let Some(carried) = ctx.carried.as_ref() {
            let delta = carried
                .to
                .map_or(Vec3::ZERO, |to| to - ctx.transform.translation);
            carry(delta, &time, &move_and_slide, &colliders, &mut ctx);
            continue;
        }
        update_grounded(&move_and_slide, &colliders, &time, &mut ctx);

        handle_crouching(&move_and_slide, &waters, &mut ctx);

        if ctx.water.level <= WaterLevel::Feet {
            // here we'd handle things like spectator, dead, noclip, etc.
            start_gravity(&time, &mut ctx);
        }

        ctx.state.orientation = ctx
            .cam
            .and_then(|e| Option::<&Transform>::copied(cams.get(e.get()).ok()))
            .map(|transform| transform.rotation)
            .unwrap_or(ctx.transform.rotation);

        let wish_velocity = calculate_wish_velocity(&ctx);
        let wish_velocity_3d = calculate_3d_wish_velocity(&ctx);
        if ctx.state.crane_height_left.is_none() {
            ctx.state.run_over = None;
        }
        update_run_over(wish_velocity, &time, &move_and_slide, &mut ctx);
        update_crane_state(wish_velocity, &time, &move_and_slide, &mut ctx);
        update_mantle_state(wish_velocity, &time, &move_and_slide, &mut ctx);
        if ctx.state.crane_height_left.is_some() {
            handle_crane_movement(wish_velocity, &time, &move_and_slide, &mut ctx);
        } else if ctx.state.mantle.is_some() {
            handle_jump(wish_velocity, &time, &colliders, &move_and_slide, &mut ctx);
            handle_mantle_movement(
                wish_velocity_3d,
                &time,
                &move_and_slide,
                &colliders,
                &mut ctx,
            );
        } else {
            handle_jump(wish_velocity, &time, &colliders, &move_and_slide, &mut ctx);

            // Friction is handled before we add in any base velocity. That way, if we are on a conveyor,
            //  we don't slow when standing still, relative to the conveyor.
            friction(&time, &colliders, &rigid_bodies, default_friction, &mut ctx);

            validate_velocity(&mut ctx);

            if ctx.water.level > WaterLevel::Feet {
                water_move(wish_velocity_3d, &time, &move_and_slide, &mut ctx);
            } else if ctx.state.grounded.is_some() {
                ground_move(wish_velocity, &time, &move_and_slide, &mut ctx);
            } else {
                air_move(wish_velocity, &time, &move_and_slide, &mut ctx);
            }
        }

        let was_grounded = ctx.state.grounded.is_some();
        update_grounded(&move_and_slide, &colliders, &time, &mut ctx);
        if was_grounded {
            handle_climbdown(wish_velocity, &move_and_slide, &time, &mut ctx);
        }
        validate_velocity(&mut ctx);

        if ctx.water.level <= WaterLevel::Feet {
            finish_gravity(&time, &mut ctx);
        }

        if ctx.state.grounded.is_some() {
            ctx.velocity.y = ctx.state.platform_velocity.y;
            ctx.state.last_ground.reset();
            ctx.state.jumped_from = None;
        } else {
            ctx.state.edge_held = None;
            ctx.state.edge_released = false;
        }
        // TODO: check_falling();
    }
}

/// A carried character's tick: swept by `delta` through move-and-slide, nothing else. Where
/// the sweep stops against a riser no taller than [`CharacterController::step_size`] and the
/// carry [`Carried::steps`], it steps up it, as a walk does: a body that walks itself and takes
/// its capsule along goes up a kerb.
fn carry(
    delta: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    colliders: &Query<ColliderComponents>,
    ctx: &mut CtxItem,
) {
    let dt = time.delta_secs().max(1.0e-6);
    ctx.state.mantle = None;
    end_crane(ctx);
    ctx.state.edge_held = None;
    let from = ctx.transform.translation;
    if delta != Vec3::ZERO {
        sweep(delta, time, move_and_slide, ctx);
        let short = (delta - (ctx.transform.translation - from)).with_y(0.0);
        let steps = ctx.carried.as_ref().is_some_and(|c| c.steps);
        if steps && short.length() > ctx.cfg.move_and_slide.skin_width {
            let direct = ctx.transform.translation;
            if !carry_step(from, delta.with_y(0.0), time, move_and_slide, ctx)
                || (ctx.transform.translation - from).xz().length() <= (direct - from).xz().length()
            {
                ctx.transform.translation = direct;
            }
        }
    }
    let moved = ctx.transform.translation - from;
    ctx.velocity.0 = moved / dt;
    update_grounded(move_and_slide, colliders, time, ctx);
    if ctx.state.grounded.is_some() {
        ctx.state.last_ground.reset();
    }
    let grounded = ctx.state.grounded.is_some();
    let stopped =
        (delta - moved).length() > CARRY_STOPPED_SKINS * ctx.cfg.move_and_slide.skin_width;
    if let Some(carried) = ctx.carried.as_mut() {
        carried.to = None;
        carried.blocked = delta - moved;
        carried.stopped = stopped;
        carried.grounded = grounded;
    }
}

/// How many skin widths short of its delta a carry is to be [`Carried::stopped`]: a sweep
/// ends a skin off what it meets, and slides that much along it.
const CARRY_STOPPED_SKINS: f32 = 3.0;

/// The character swept by `movement` through move-and-slide, depenetrated.
fn sweep(movement: Vec3, time: &Time, move_and_slide: &EnvironmentMoveAndSlide, ctx: &mut CtxItem) {
    let dt = time.delta_secs().max(1.0e-6);
    let out = move_and_slide.move_and_slide(
        ctx.derived.collider(&ctx.state),
        ctx.transform.translation,
        ctx.transform.rotation,
        movement / dt,
        time.delta(),
        &ctx.cfg.move_and_slide,
        &ctx.cfg.filter,
        |hit| {
            ctx.output.touching_entities.push(hit.into());
            MoveAndSlideHitResponse::Accept
        },
    );
    ctx.transform.translation = out.position;
    depenetrate_character(move_and_slide, ctx);
}

/// A carry's step: from `from`, up by the step (or what is overhead), along `flat`, and down onto
/// a walkable top within the lift. False, the character anywhere, when there is none.
fn carry_step(
    from: Vec3,
    flat: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) -> bool {
    ctx.transform.translation = from;
    let lift = cast_move(Vec3::Y * ctx.cfg.step_size, move_and_slide, ctx)
        .map_or(ctx.cfg.step_size, |hit| hit.distance);
    ctx.transform.translation += Vec3::Y * lift;
    sweep(flat, time, move_and_slide, ctx);
    let walkable = |hit: &MoveHitData| hit.normal1.y >= ctx.cfg.min_walk_cos;
    let mut down = cast_move(Vec3::NEG_Y * lift, move_and_slide, ctx);
    // A frame's carry at a walk takes the capsule only onto the riser's edge (a slanted
    // contact): onto its top a little further on, as a walk's step does.
    if !down.as_ref().is_some_and(walkable) {
        let ahead = flat.normalize_or_zero() * ctx.cfg.min_step_ledge_space * 0.5;
        let here = ctx.transform.translation;
        ctx.transform.translation += ahead;
        let top = cast_move(Vec3::NEG_Y * lift, move_and_slide, ctx);
        if top.as_ref().is_some_and(walkable) {
            down = top;
        } else {
            ctx.transform.translation = here;
        }
    }
    let Some(down) = down.filter(walkable) else {
        return false;
    };
    ctx.transform.translation += Vec3::NEG_Y * down.distance;
    depenetrate_character(move_and_slide, ctx);
    true
}

fn depenetrate_character(move_and_slide: &EnvironmentMoveAndSlide, ctx: &mut CtxItem) {
    let offset = move_and_slide.depenetrate(
        ctx.derived.collider(&ctx.state),
        ctx.transform.translation,
        ctx.transform.rotation,
        &((&ctx.cfg.move_and_slide).into()),
        &ctx.cfg.filter,
    );
    ctx.transform.translation += offset;
}

fn ground_move(
    wish_velocity: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) {
    ctx.velocity.y = 0.0;
    ground_accelerate(wish_velocity, ctx.cfg.acceleration_hz, time, ctx);
    ctx.velocity.y = 0.0;

    ctx.velocity.0 += ctx.state.platform_velocity;
    let speed = ctx.velocity.length();

    if speed < 0.01 {
        // zero velocity out and remove base
        ctx.velocity.0 = -ctx.state.platform_velocity;
        return;
    }

    let mut movement = ctx.velocity.0 * time.delta_secs();
    movement.y = 0.0;

    let kept = keep_off_edge(movement, wish_velocity, time, move_and_slide, ctx);
    if kept != movement {
        let dt = time.delta_secs().max(1.0e-6);
        ctx.velocity.x = kept.x / dt;
        ctx.velocity.z = kept.z / dt;
        movement = kept;
        if movement.length_squared() < 1.0e-10 {
            ctx.velocity.0 -= ctx.state.platform_velocity;
            snap_to_ground(move_and_slide, ctx);
            return;
        }
    }

    let hit = cast_move(movement, move_and_slide, ctx);

    if hit.is_none() {
        ctx.transform.translation += movement;
        ctx.velocity.0 -= ctx.state.platform_velocity;
        depenetrate_character(move_and_slide, ctx);
        snap_to_ground(move_and_slide, ctx);
        return;
    };

    step_move(time, move_and_slide, ctx);

    ctx.velocity.0 -= ctx.state.platform_velocity;
    snap_to_ground(move_and_slide, ctx);
}

/// A ground move of `movement` that would leave the character over a drop deeper than
/// [`CharacterController::safe_drop`] is held at the edge: turned along it where it runs along
/// it (the share of it that does), stopped where it goes straight over. Held into the drop for
/// [`CharacterController::edge_hang_after`], it goes over and climbs down into a hang; a climb
/// down asked for (backing off) goes over at once.
fn keep_off_edge(
    movement: Vec3,
    wish_velocity: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) -> Vec3 {
    let Some(safe) = ctx.cfg.safe_drop else {
        ctx.state.edge_held = None;
        ctx.state.edge_released = false;
        return movement;
    };
    let climbing_down = ctx
        .input
        .climbdown
        .as_ref()
        .is_some_and(|t| t.elapsed() <= ctx.cfg.climbdown_input_buffer)
        && (ctx.cam.is_none() || ctx.input.last_movement.is_some_and(|m| m.y < 0.0));
    // A hold turns the move along the edge, and the turned move is over no drop: while the run
    // it held is still asked for and still goes over, the hold goes on with that run kept, or
    // every other tick began a new hold from the turned move, the run slowing and swinging along
    // the edge (a jump pressed two frames into it left at 45 degrees and fell short of a gap the
    // run cleared).
    let held_run_asked = ctx.state.edge_held.is_some()
        && wish_velocity
            .normalize_or_zero()
            .dot(ctx.state.edge_velocity.normalize_or_zero())
            > 0.9
        && over_drop(
            ctx.state.edge_velocity * time.delta_secs(),
            safe,
            move_and_slide,
            ctx,
        );
    if ctx.input.go_over_edge
        || (!held_run_asked && !over_drop(movement, safe, move_and_slide, ctx))
    {
        ctx.state.edge_held = None;
        ctx.state.edge_released = false;
        return movement;
    }
    if ctx.state.edge_released {
        // Going over: the climb down takes hold as the ground goes.
        ctx.input.climbdown = Some(Stopwatch::new());
        return movement;
    }
    if climbing_down {
        ctx.state.edge_held = None;
        return movement;
    }
    let held = match ctx.state.edge_held {
        Some(held) => held + time.delta(),
        None => {
            ctx.state.edge_velocity = ctx.velocity.with_y(0.0) - ctx.state.platform_velocity;
            Duration::ZERO
        }
    };
    if held >= ctx.cfg.edge_hang_after {
        ctx.state.edge_held = None;
        ctx.state.edge_released = true;
        ctx.input.climbdown = Some(Stopwatch::new());
        return movement;
    }
    ctx.state.edge_held = Some(held);
    // Along the edge: the move turned toward it, the turn that keeps the most of it first.
    for degrees in [15.0_f32, 30.0, 45.0, 60.0, 75.0] {
        let turn = degrees.to_radians();
        for sign in [1.0, -1.0] {
            let along = Quat::from_rotation_y(sign * turn) * movement * turn.cos();
            if !over_drop(along, safe, move_and_slide, ctx) {
                return along;
            }
        }
    }
    Vec3::ZERO
}

/// Whether the character moved by `movement` stands over a drop deeper than `safe`: nothing
/// that deep under the middle of its soles, nor a footprint further along the move. Its middle,
/// not its whole shape: a body stops with its toes over the edge, not standing on its heel's rim
/// with the rest of it over the drop. A footprint on: a crack narrower than the soles (between
/// two roofs, over a gutter) is stepped over, not a drop, though the middle of the soles passes
/// over nothing.
fn over_drop(
    movement: Vec3,
    safe: f32,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) -> bool {
    const PROBE: f32 = 0.05;
    let collider = ctx.derived.collider(&ctx.state);
    let aabb = collider.aabb(Vec3::ZERO, Rotation::default(), 0.0);
    let soles = ctx.transform.translation + movement + Vec3::Y * (aabb.min.y + PROBE);
    let footprint = (aabb.max.x - aabb.min.x).min(aabb.max.z - aabb.min.z);
    // A drop measured from the ground under the soles: they ride a skin over it, and the cast
    // stops a skin short of what it meets, so a cast of `safe` alone called a drop of exactly
    // `safe` deeper (a 4 m roof with a 4 m safe drop was held at and hung from).
    let reach = safe + 2.0 * ctx.cfg.move_and_slide.skin_width;
    let ground_under = |at: Vec3| {
        move_and_slide
            .cast_move(
                &Collider::sphere(PROBE),
                at,
                Quat::IDENTITY,
                Vec3::NEG_Y * reach,
                ctx.cfg.move_and_slide.skin_width,
                &ctx.cfg.filter,
            )
            .is_some()
    };
    if ground_under(soles) {
        return false;
    }
    // The probe's own reach included: ground that far on is under the soles' front edge.
    let along = movement.with_y(0.0).normalize_or_zero();
    along == Vec3::ZERO || !ground_under(soles + along * (footprint - PROBE))
}

fn ground_accelerate(wish_velocity: Vec3, acceleration_hz: f32, time: &Time, ctx: &mut CtxItem) {
    let Ok((wish_dir, wish_speed)) = Dir3::new_and_length(wish_velocity) else {
        return;
    };
    let current_speed = ctx.velocity.dot(*wish_dir);
    let add_speed = wish_speed - current_speed;

    if add_speed <= 0.0 {
        return;
    }

    let accel_speed = wish_speed * acceleration_hz * time.delta_secs();
    let accel_speed = f32::min(accel_speed, add_speed);

    ctx.velocity.0 += accel_speed * wish_dir;
}

fn air_move(
    wish_velocity: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) {
    air_accelerate(wish_velocity, ctx.cfg.air_acceleration_hz, time, ctx);
    ctx.velocity.0 += ctx.state.platform_velocity;

    step_move(time, move_and_slide, ctx);

    ctx.velocity.0 -= ctx.state.platform_velocity;
}

fn air_accelerate(wish_velocity: Vec3, acceleration_hz: f32, time: &Time, ctx: &mut CtxItem) {
    let Ok((wish_dir, wish_speed)) = Dir3::new_and_length(wish_velocity) else {
        return;
    };
    let wishspd = f32::min(wish_speed, ctx.cfg.max_air_wish_speed);
    let current_speed = ctx.velocity.dot(*wish_dir);

    let add_speed = wishspd - current_speed;

    if add_speed <= 0.0 {
        return;
    }

    let accel_speed = wish_speed * acceleration_hz * time.delta_secs();
    let accel_speed = f32::min(accel_speed, add_speed);

    ctx.velocity.0 += accel_speed * wish_dir;
}

fn water_move(
    mut wish_velocity: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) {
    if ctx.input.swim_up {
        ctx.input.swim_up = false;
        wish_velocity += Vec3::Y * ctx.cfg.speed;
    };
    // Avoid Space + W + Look up to go faster than either alone
    wish_velocity = wish_velocity.clamp_length_max(ctx.cfg.speed);
    if wish_velocity == Vec3::ZERO {
        wish_velocity -= Vec3::Y * ctx.cfg.water_gravity;
    };
    wish_velocity *= ctx.cfg.water_slowdown;

    water_accelerate(wish_velocity, ctx.cfg.water_acceleration_hz, time, ctx);
    ctx.velocity.0 += ctx.state.platform_velocity;

    step_move(time, move_and_slide, ctx);

    ctx.velocity.0 -= ctx.state.platform_velocity;
}

fn water_accelerate(wish_velocity: Vec3, acceleration_hz: f32, time: &Time, ctx: &mut CtxItem) {
    let Ok((wish_dir, wish_speed)) = Dir3::new_and_length(wish_velocity) else {
        return;
    };
    let current_speed = ctx.velocity.dot(*wish_dir);
    let add_speed = wish_speed - current_speed;

    if add_speed <= 0.0 {
        return;
    }

    let accel_speed = wish_speed * acceleration_hz * time.delta_secs();
    let accel_speed = f32::min(accel_speed, add_speed);

    ctx.velocity.0 += accel_speed * wish_dir;
}

fn step_move(time: &Time, move_and_slide: &EnvironmentMoveAndSlide, ctx: &mut CtxItem) {
    let original_position = ctx.transform.translation;
    let original_velocity = ctx.velocity.0;
    let original_touching_entities = ctx.output.touching_entities.clone();

    // Slide the direct path
    move_character(time, move_and_slide, ctx);

    let down_touching_entities = ctx.output.touching_entities.clone();
    let down_position = ctx.transform.translation;
    let down_velocity = ctx.velocity.0;

    // Step up. A full step's lift first; under a low lintel that lift raises the body into
    // what the doorway leaves no room for, so the step is tried again at half the lift, and
    // half again: a 3 cm sill in a 2 m doorway is stepped over at the lift that clears both.
    let down = (down_position, down_velocity, down_touching_entities);
    let down_dist = down.0.xz().distance_squared(original_position.xz());
    let mut lift = ctx.cfg.step_size;
    let mut stepable = false;
    for _ in 0..STEP_LIFTS {
        ctx.transform.translation = original_position;
        ctx.velocity.0 = original_velocity;
        ctx.output.touching_entities = original_touching_entities.clone();
        let ok = step_up(time, move_and_slide, ctx, lift, original_velocity);
        stepable |= ok;
        if ok {
            let up_dist = ctx
                .transform
                .translation
                .xz()
                .distance_squared(original_position.xz());
            if up_dist > down_dist {
                ctx.velocity.y = down.1.y;
                ctx.state.last_step_up.reset();
                return;
            }
        }
        lift *= 0.5;
    }
    // No lift went further than the direct slide.
    ctx.transform.translation = down.0;
    ctx.velocity.0 = down.1;
    ctx.output.touching_entities = down.2;
    if stepable {
        // A riser under a lift that has room to stand past it and walkable ground under the
        // lifted body, met this tick short of carrying the soles over its edge (the lifted body
        // came down on the floor it left): the tick ends at its face, and the move keeps its
        // speed to step up it the next. The slide had spent the move's speed into the face as
        // into a wall, and the run started again from rest at every riser it met that way.
        ctx.velocity.x = original_velocity.x;
        ctx.velocity.z = original_velocity.z;
    }
}

/// How many lifts a step is tried at: the full `step_size`, then halves of it.
const STEP_LIFTS: usize = 4;

/// Within this much of the skin's width off a wall a body is at its face (m), and within this
/// much of the height it was lifted from it is back on the floor it left.
const AT_FACE: f32 = 0.005;

/// One try at a step: up by `lift` (or to what is overhead), forward, down onto what is there.
/// False when there is no room to stand ahead or nothing walkable to land on; the caller puts
/// the body back.
fn step_up(
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
    lift: f32,
    original_velocity: Vec3,
) -> bool {
    let at_face = cast_move(
        original_velocity.with_y(0.0) * time.delta_secs(),
        move_and_slide,
        ctx,
    )
    .is_some_and(|h| h.distance <= AT_FACE);

    let cast_dir = Dir3::Y;
    let cast_len = lift;

    let hit = cast_move(cast_dir * cast_len, move_and_slide, ctx);

    let dist = hit.map(|hit| hit.distance).unwrap_or(cast_len);
    ctx.transform.translation += cast_dir * dist;

    // Verify we have enough space to stand
    let hit = cast_move(
        ctx.velocity.normalize_or_zero() * ctx.cfg.min_step_ledge_space,
        move_and_slide,
        ctx,
    );
    if hit.is_some() {
        return false;
    }

    // try to slide from upstairs
    move_character(time, move_and_slide, ctx);

    let cast_dir = Dir3::NEG_Y;
    let mut hit = cast_move(cast_dir * cast_len, move_and_slide, ctx);

    // Moving slowly, a frame's advance never carries the body past the skin gap onto the step
    // (or only onto its edge, a slanted contact): step onto its top a little further on, in the
    // space the ledge check just cleared. A body that was at the riser's face all along and comes
    // down on the floor it left is as short of the step, and would be next tick too: at 0.9 m/s a
    // 60 Hz tick is 15 mm, the skin's width.
    let onto = |h: MoveHitData| h.normal1.y >= ctx.cfg.min_walk_cos;
    let floor_it_left = |h: MoveHitData| at_face && h.distance > dist - AT_FACE;
    if !hit.is_some_and(|h| onto(h) && !floor_it_left(h)) {
        let ahead =
            original_velocity.with_y(0.0).normalize_or_zero() * ctx.cfg.min_step_ledge_space * 0.5;
        if ahead != Vec3::ZERO {
            let here = ctx.transform.translation;
            ctx.transform.translation += ahead;
            let top = cast_move(cast_dir * cast_len, move_and_slide, ctx);
            if top.is_some_and(|t| onto(t) && !floor_it_left(t)) {
                hit = top;
            } else {
                ctx.transform.translation = here;
            }
        }
    }

    // If we either fall or slide down, the step is no step
    let Some(hit) = hit.filter(|h| h.normal1.y >= ctx.cfg.min_walk_cos) else {
        return false;
    };
    ctx.transform.translation += cast_dir * hit.distance;
    depenetrate_character(move_and_slide, ctx);
    true
}

fn handle_crane_movement(
    wish_velocity: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) {
    let Some(crane_height) = ctx.state.crane_height_left else {
        return;
    };
    ctx.velocity.y = 0.0;
    ground_accelerate(wish_velocity, ctx.cfg.acceleration_hz, time, ctx);
    ctx.velocity.y = 0.0;
    ctx.velocity.0 += ctx.state.platform_velocity;

    let Ok((vel_dir, speed)) = Dir3::new_and_length(ctx.velocity.0) else {
        end_crane(ctx);
        ctx.velocity.0 -= ctx.state.platform_velocity;
        return;
    };

    let wish_dir = if let Ok(wish_dir) = Dir3::new(wish_velocity) {
        wish_dir
    } else {
        vel_dir
    };
    ctx.velocity.0 -= ctx.state.platform_velocity;
    // Check wall
    let cast_dir = wish_dir;
    let cast_len = ctx.cfg.min_crane_ledge_space;
    let Some(wall_hit) = cast_move(cast_dir * cast_len, move_and_slide, ctx) else {
        // nothing to move onto
        end_crane(ctx);
        return;
    };
    let wall_normal = vec3(wall_hit.normal1.x, 0.0, wall_hit.normal1.z).normalize_or_zero();

    if (-wall_normal).dot(*wish_dir) < ctx.cfg.min_crane_cos {
        end_crane(ctx);
        return;
    }

    let cast_dir = Vec3::Y;
    let lift_speed = ctx.state.run_over.unwrap_or(ctx.cfg.crane_speed);
    let cast_len = (lift_speed * time.delta_secs()).min(crane_height);
    let top_hit = cast_move(cast_dir * cast_len, move_and_slide, ctx);
    let travel_dist = top_hit.map(|hit| hit.distance).unwrap_or(cast_len);

    ctx.transform.translation += cast_dir * travel_dist;
    let velocity_stash = ctx.velocity.0;
    if ctx.state.run_over.is_none() {
        // A climb holds its place at the wall; a run going over keeps going at it.
        **ctx.velocity = ctx.state.platform_velocity;
    }
    move_character(time, move_and_slide, ctx);
    **ctx.velocity = velocity_stash;

    *ctx.state.crane_height_left.as_mut().unwrap() = if top_hit.is_some() {
        0.0
    } else {
        (crane_height - travel_dist).max(0.0)
    };
    ctx.state.last_step_up.reset();

    if ctx.state.crane_height_left.unwrap() != 0.0 {
        let cast_dir = vel_dir;
        let cast_len = ctx.cfg.min_crane_ledge_space;
        if cast_move(cast_dir * cast_len, move_and_slide, ctx).is_none() {
            ctx.transform.translation += cast_dir * speed * time.delta_secs();
            depenetrate_character(move_and_slide, ctx);
            end_crane(ctx);
        }
        return;
    }

    let cast_dir = vel_dir;
    let cast_len = ctx.cfg.min_crane_ledge_space;
    if cast_move(cast_dir * cast_len, move_and_slide, ctx).is_some() {
        end_crane(ctx);
        return;
    }
    ctx.transform.translation += cast_dir * speed * time.delta_secs();
    depenetrate_character(move_and_slide, ctx);
    end_crane(ctx);
}

fn handle_mantle_movement(
    wish_velocity: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    colliders: &Query<ColliderComponents>,
    ctx: &mut CtxItem,
) {
    let Some(mut mantle_state) = ctx.state.mantle.take() else {
        return;
    };

    ctx.velocity.0 = Vec3::ZERO;

    let Some((_wall_point, wall_normal)) =
        held_wall_normal(mantle_state.wall_normal, move_and_slide, ctx)
    else {
        // Stop mantling if the wall held is not close enough to us.
        return;
    };
    mantle_state.wall_normal = wall_normal;
    let Some(hit) = cast_move(
        -wall_normal * ctx.cfg.max_ledge_grab_distance,
        move_and_slide,
        ctx,
    ) else {
        // Stop mantling if the nearest wall isn't within the max grab distance.
        return;
    };

    {
        let mantle_output = ctx.output.mantle.insert(MantleOutput {
            wall_normal,
            ledge_position: hit.point1,
            wall_entity: hit.entity,
        });
        if let Ok(platform) = colliders.get(mantle_output.wall_entity) {
            calculate_platform_movement(mantle_output.ledge_position, &platform, time, ctx);
        }
    }

    let climb_dir = Vec3::Y;
    // Along the wall more than into or out of it, the move is sideways and the hang keeps its
    // height.
    let along = wall_normal.cross(Vec3::Y).normalize_or_zero();
    let flat_wish = vec3(wish_velocity.x, 0.0, wish_velocity.z).normalize_or_zero();
    let aside = flat_wish.dot(along);
    let sideways = ctx.cfg.shimmy_speed > 0.0
        && aside.abs() > flat_wish.dot(vec3(wall_normal.x, 0.0, wall_normal.z)).abs();
    let wish_y = match sideways {
        true => 0.0,
        false => calc_climb_factor(ctx, wish_velocity, wall_normal),
    };

    let mut climb_dist =
        (ctx.cfg.mantle_speed * time.delta_secs() * wish_y).min(mantle_state.height_left);
    if mantle_state.height_left - climb_dist
        > ctx.cfg.mantle_height - ctx.cfg.min_ledge_grab_space.size().y
    {
        climb_dist = mantle_state.height_left - ctx.cfg.mantle_height
            + ctx.cfg.min_ledge_grab_space.size().y;
    }

    let top_hit = cast_move(climb_dir * climb_dist, move_and_slide, ctx);
    let travel_dist =
        top_hit.map(|hit| hit.distance).unwrap_or(climb_dist.abs()) * climb_dist.signum();

    ctx.velocity.0 = climb_dir * travel_dist / time.delta_secs() + ctx.state.platform_velocity;
    move_character(time, move_and_slide, ctx);
    ctx.velocity.0 -= ctx.state.platform_velocity;

    mantle_state.height_left -= travel_dist;
    // Along the wall the hang goes sideways, for as long as there is ledge to hold there: a
    // move past its end, or into a wall across it, stays where it is.
    if sideways {
        let (from, climbing) = (ctx.transform.translation, ctx.velocity.0);
        ctx.velocity.0 = along * aside.signum() * ctx.cfg.shimmy_speed;
        move_character(time, move_and_slide, ctx);
        let shimmied = ctx.velocity.0;
        // The ledge is looked for a body's half width further along: both hands are to have
        // it, not the trailing one alone as the body rounds the wall's end.
        let stepped = ctx.transform.translation;
        ctx.transform.translation += along * aside.signum() * ctx.derived.radius(&ctx.state);
        let ahead = available_mantle_height(-*wall_normal, time, move_and_slide, ctx);
        ctx.transform.translation = stepped;
        match ahead {
            Some((there, _))
                if (there.height_left - mantle_state.height_left).abs() < SHIMMY_STEP =>
            {
                mantle_state.height_left = there.height_left;
                ctx.velocity.0 = climbing + shimmied;
            }
            _ => {
                ctx.transform.translation = from;
                ctx.velocity.0 = climbing;
            }
        }
    }
    if climb_dist > 0.0 {
        ctx.state.last_step_up.reset();
    } else {
        ctx.state.last_step_down.reset();
    }
    ctx.state.mantle = Some(mantle_state);
}

/// How far a ledge's height may change under a hang going sideways along it (m): past that it
/// is another ledge.
const SHIMMY_STEP: f32 = 0.1;

fn calc_climb_factor(ctx: &CtxItem, wish_velocity: Vec3, wall_normal: Dir3) -> f32 {
    // TODO: maybe do something smarter?
    if wish_velocity.length_squared() < 0.01 {
        return 0.0;
    }
    // A character with no camera has no look to pitch up or down the wall, and its orientation
    // need not follow its travel (a third-person body under a fixed capsule): the move itself
    // says which way. Into the wall is up, away from it down, along it neither.
    if ctx.cam.is_none() {
        let flat = vec3(wish_velocity.x, 0.0, wish_velocity.z).normalize_or_zero();
        let wall = vec3(wall_normal.x, 0.0, wall_normal.z).normalize_or_zero();
        return (flat.dot(-wall) * ctx.cfg.climb_sensitivity).clamp(-1.0, 1.0);
    }
    // positive when looking at the wall or above it, negative when looking down
    let movement = ctx.input.last_movement.unwrap_or_default().y;
    let cos = (forward(ctx.state.orientation) * movement.abs()).y;
    let factor = ((cos + ctx.cfg.climb_reverse_sin) * ctx.cfg.climb_sensitivity).clamp(-1.0, 1.0);
    if movement < 0.0 { -factor } else { factor }
}

/// Whether a ledge met in the air is taken unasked: the character's own jump, the move into
/// the wall ([`available_ledge_height`] and [`available_mantle_height`] look along it), and an
/// input that lets it. Hung from wherever the hands reach it (the mantle's own reach); stood on
/// only if the jump could have reached its top ([`within_jump`]).
fn catching(ctx: &CtxItem) -> bool {
    ctx.cfg.catch_after_jump
        && ctx.input.parkour
        && ctx.state.jumped_from.is_some()
        && ctx.state.grounded.is_none()
        && ctx.input.last_movement.is_some()
}

/// Whether a ledge whose top is at `top` (m) is within the reach of the jump the character is in:
/// no higher over its take-off than the jump's own height. A ledge over that is climbed when the
/// climb is asked, never caught by a tap.
fn within_jump(ctx: &CtxItem, top: f32) -> bool {
    ctx.state
        .jumped_from
        .is_some_and(|from| top - from <= ctx.cfg.jump_height)
}

/// A run at a wall over the step and under [`CharacterController::run_over_height`], with room
/// to land on its top, goes over it: a crane whose lift ends as the run reaches the face
/// ([`CharacterControllerState::run_over`]), so the run loses no time at it.
fn update_run_over(
    wish_velocity: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) {
    if !ctx.input.parkour
        || ctx.cfg.run_over_height <= ctx.cfg.step_size
        || ctx.state.grounded.is_none()
        || ctx.state.crane_height_left.is_some()
        || ctx.state.mantle.is_some()
    {
        return;
    }
    let Ok(into) = Dir3::new(wish_velocity.with_y(0.0)) else {
        return;
    };
    let approach = (ctx.velocity.0 - ctx.state.platform_velocity)
        .with_y(0.0)
        .dot(*into);
    if approach < ctx.cfg.run_over_speed {
        return;
    }
    let Some(wall) = cast_move(into * ctx.cfg.min_crane_ledge_space, move_and_slide, ctx) else {
        return;
    };
    let Some(Ledge {
        height,
        top,
        wall: face,
    }) = available_ledge_height(
        wish_velocity,
        ctx.cfg.min_crane_ledge_space,
        ctx.cfg.min_crane_cos,
        ctx.cfg.run_over_height,
        time,
        move_and_slide,
        ctx,
    )
    else {
        return;
    };
    // Under the step's lift (the ledge height carries two skins), the step takes it.
    if height <= ctx.cfg.step_size + 2.0 * ctx.cfg.move_and_slide.skin_width {
        return;
    }
    // Onto a top the body stands on: its whole footprint on past the face, at about the top's
    // height. The ledge check asks for less room than a body is wide, and over a rail with a
    // wall half a metre behind it the run went over and down into the slot.
    if !top_to_stand_on(into, wall.distance, move_and_slide, ctx) {
        return;
    }
    // Up by the time the run has come to the face: at least a tick's worth of the run.
    let to_face = wall.distance.max(approach * time.delta_secs());
    ctx.state.run_over = Some((approach * height / to_face).max(ctx.cfg.crane_speed));
    ctx.state.crane_height_left = Some(height);
    ctx.state.crane_top = Some(top);
    ctx.state.crane_wall = Some(face);
    ctx.state.mantle = None;
    ctx.input.craned = None;
    ctx.input.jumped = None;
    ctx.input.mantled = None;
    ctx.input.tac = None;
}

/// Whether there is a top to stand on past a face `to_face` ahead along `into`, over the step and
/// at most [`CharacterController::run_over_height`] up: the body lifted to that height and moved
/// on by the face and its own footprint has room there, and the top under the middle of its soles
/// is walkable and in that window. Read off the top itself: the ledge check's height can run over
/// the cap (a 0.75 m wall was run over at a 0.7 m cap) and its landing reach can find the floor
/// past a thin rail.
fn top_to_stand_on(
    into: Dir3,
    to_face: f32,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) -> bool {
    const PROBE: f32 = 0.05;
    let original = ctx.transform.translation;
    let collider = ctx.derived.collider(&ctx.state);
    let aabb = collider.aabb(Vec3::ZERO, Rotation::default(), 0.0);
    let footprint = (aabb.max.x - aabb.min.x).max(aabb.max.z - aabb.min.z);
    let skin = ctx.cfg.move_and_slide.skin_width;
    let lift = ctx.cfg.run_over_height + LANDING_CLEARANCE;
    ctx.transform.translation.y += lift;
    let on = *into * (to_face + footprint);
    let clear = cast_move(on, move_and_slide, ctx).is_none();
    ctx.transform.translation += on;
    // Under the middle of the soles there, as the edge hold measures standing.
    let soles = ctx.transform.translation + Vec3::Y * (aabb.min.y + PROBE);
    ctx.transform.translation = original;
    if !clear {
        return false;
    }
    let Some(hit) = move_and_slide.cast_move(
        &Collider::sphere(PROBE),
        soles,
        Quat::IDENTITY,
        Vec3::NEG_Y * lift,
        skin,
        &ctx.cfg.filter,
    ) else {
        return false;
    };
    // How high the top is over the soles where they ride now (the probe stops a skin short).
    let top = lift - hit.distance - skin;
    hit.normal1.y >= ctx.cfg.min_walk_cos
        && top > ctx.cfg.step_size - skin
        && top <= ctx.cfg.run_over_height
}

fn update_crane_state(
    wish_velocity: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) {
    let asked = ctx
        .input
        .craned
        .as_ref()
        .is_some_and(|t| t.elapsed() <= ctx.cfg.crane_input_buffer);
    if !asked {
        // Unasked, a ledge is only ever taken: a climb in progress is left to go on, and a
        // ledge out of the jump's reach changes nothing (a refused catch had ended the pull up
        // it met in progress, and the body's climb up a 3 m wall stepped its root 23 cm).
        if !catching(ctx) || ctx.state.crane_height_left.is_some() || ctx.state.mantle.is_some() {
            return;
        }
        let Some(ledge) = available_crane_height(wish_velocity, time, move_and_slide, ctx) else {
            return;
        };
        let soles = ctx.transform.translation.y + ctx.derived.pos_to_feet_dist(&ctx.state);
        if !within_jump(
            ctx,
            soles + ledge.height - 2.0 * ctx.cfg.move_and_slide.skin_width,
        ) {
            return;
        }
        take_crane(ledge, ctx);
        return;
    }

    let Some(ledge) = available_crane_height(wish_velocity, time, move_and_slide, ctx) else {
        end_crane(ctx);
        // A ledge over the crane's reach that a jump and the catch at its top still get to is
        // jumped at: whoever holds "up" at a wall means to go up it. A wall with no ledge in
        // reach is left alone, so holding the crane at one does not bounce.
        if ctx.state.grounded.is_some() && ctx.input.jumped.is_none() {
            let body =
                ctx.derived.pos_to_head_dist(&ctx.state) - ctx.derived.pos_to_feet_dist(&ctx.state);
            let reach = ctx.cfg.jump_height + body;
            if available_ledge_height(
                wish_velocity,
                ctx.cfg.min_crane_ledge_space,
                ctx.cfg.min_crane_cos,
                reach,
                time,
                move_and_slide,
                ctx,
            )
            .is_some()
            {
                ctx.input.jumped = Some(Stopwatch::new());
            } else if ctx.cfg.wall_run_height > 0.0 {
                // Over a jump's reach, a ledge is still run up to by a character coming at its
                // wall fast enough: its speed goes up the wall, and the jump is as high as the
                // catch at the ledge needs.
                let approach = match Dir3::new(vec3(wish_velocity.x, 0.0, wish_velocity.z)) {
                    Ok(into) => ctx.velocity.0.dot(*into),
                    Err(_) => 0.0,
                };
                if approach >= ctx.cfg.wall_run_speed
                    && let Some(ledge) = available_ledge_height(
                        wish_velocity,
                        ctx.cfg.min_crane_ledge_space,
                        ctx.cfg.min_crane_cos,
                        reach + ctx.cfg.wall_run_height,
                        time,
                        move_and_slide,
                        ctx,
                    )
                {
                    let jump = (ledge.height - body + WALL_RUN_OVER).clamp(
                        ctx.cfg.jump_height,
                        ctx.cfg.jump_height + ctx.cfg.wall_run_height,
                    );
                    ctx.state.wall_run = Some(jump);
                    ctx.input.jumped = Some(Stopwatch::new());
                }
            }
        }
        return;
    };

    take_crane(ledge, ctx);
}

/// A crane over `ledge` begins.
/// The crane ends: what it said of its ledge (the top, the wall) goes with it, so nothing reads
/// a crane's ledge once it is over.
fn end_crane(ctx: &mut CtxItem) {
    ctx.state.crane_height_left = None;
    ctx.state.crane_top = None;
    ctx.state.crane_wall = None;
}

fn take_crane(ledge: Ledge, ctx: &mut CtxItem) {
    ctx.input.craned = None;
    // Ensure we don't immediately jump on the surface if crane and jump are bound to the same key
    ctx.input.jumped = None;
    ctx.input.mantled = None;
    ctx.input.tac = None;

    ctx.state.mantle = None;
    ctx.state.crane_height_left = Some(ledge.height);
    ctx.state.crane_top = Some(ledge.top);
    ctx.state.crane_wall = Some(ledge.wall);
}

fn available_crane_height(
    wish_velocity: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) -> Option<Ledge> {
    available_ledge_height(
        wish_velocity,
        ctx.cfg.min_crane_ledge_space,
        ctx.cfg.min_crane_cos,
        ctx.cfg.crane_height,
        time,
        move_and_slide,
        ctx,
    )
}

/// How far past the height its hands need a run up a wall is aimed (m): the catch is made on
/// the way up, not at the very top of the rise.
const WALL_RUN_OVER: f32 = 0.25;

/// How far over a ledge the room to land on it is looked for (m).
const LANDING_CLEARANCE: f32 = 0.05;

/// A ledge a climb can go over.
#[derive(Clone, Copy, Debug)]
struct Ledge {
    /// How far the body rises to go onto it from where it is (m), two skins over its top.
    height: f32,
    /// The height of its top, where the probe landing on it met it.
    top: f32,
    /// Its wall's normal over the ground, out of the wall.
    wall: Vec3,
}

fn available_ledge_height(
    wish_velocity: Vec3,
    min_depth: f32,
    min_cos: f32,
    max_height: f32,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) -> Option<Ledge> {
    let original_position = ctx.transform.translation;
    let original_velocity = ctx.velocity.0;

    let wish_dir = if let Ok(wish_dir) = Dir3::new(wish_velocity) {
        wish_dir
    } else if let Ok(vel_dir) = Dir3::new(vec3(ctx.velocity.0.x, 0.0, ctx.velocity.0.z)) {
        vel_dir
    } else {
        ctx.velocity.0 = original_velocity;
        return None;
    };

    ctx.velocity.y = 0.0;
    ground_accelerate(wish_velocity, ctx.cfg.acceleration_hz, time, ctx);
    ctx.velocity.y = 0.0;
    ctx.velocity.0 += ctx.state.platform_velocity;

    // Check wall
    let cast_dir = wish_dir;
    let cast_len = min_depth;
    let Some(wall_hit) = cast_move(cast_dir * cast_len, move_and_slide, ctx) else {
        // nothing to move onto
        ctx.velocity.0 = original_velocity;
        return None;
    };
    let wall_normal = vec3(wall_hit.normal1.x, 0.0, wall_hit.normal1.z).normalize_or_zero();

    if (-wall_normal).dot(*wish_dir) < min_cos {
        ctx.velocity.0 = original_velocity;
        return None;
    }

    // step up
    let cast_dir = Dir3::Y;
    let cast_len = max_height;

    let hit = cast_move(cast_dir * cast_len, move_and_slide, ctx);

    let up_dist = hit.map(|hit| hit.distance).unwrap_or(cast_len);
    ctx.transform.translation += cast_dir * up_dist;

    // Move onto ledge (penetration explicitly allowed since the ledge can be below a wall)
    ctx.transform.translation += -wall_normal * min_depth;

    // Move down
    let cast_dir = Dir3::NEG_Y;
    let cast_len = up_dist;
    let Some(down_dist) =
        cast_move(cast_dir * cast_len, move_and_slide, ctx).map(|hit| hit.distance)
    else {
        ctx.transform.translation = original_position;
        ctx.velocity.0 = original_velocity;
        return None;
    };
    // The down cast stops a skin above the ledge. A body lifted exactly that far and cast
    // forward grazes the ledge's edge within its skin, so the landing reads as blocked: lift it
    // clear of the edge.
    let ledge_height = up_dist - down_dist + 2.0 * ctx.cfg.move_and_slide.skin_width;

    // Okay, we found a potentially ledge!
    ctx.transform.translation = original_position;

    // step up, and a little over: a body cast forward two skins above the ledge still grazes
    // its top somewhere along the cast about one time in two (a hit 0.17 m in, its normal the
    // ledge's own), and a body hanging still under the ledge then hangs there for good, since
    // nothing changes for the next try. The room to land is looked for clear of the surface.
    ctx.transform.translation.y += ledge_height + LANDING_CLEARANCE;

    // check the full climb

    // make sure we have enough space to land
    let cast_dir = -wall_normal;
    let cast_len = min_depth;
    if cast_move(cast_dir * cast_len, move_and_slide, ctx).is_some() {
        ctx.transform.translation = original_position;
        ctx.velocity.0 = original_velocity;
        return None;
    };
    ctx.transform.translation += cast_dir * cast_len;

    let cast_dir = Dir3::NEG_Y;
    let cast_len = ledge_height + LANDING_CLEARANCE;
    let hit = cast_move(cast_dir * cast_len, move_and_slide, ctx);

    // Reset KCC from speculative climb to actual current state
    ctx.transform.translation = original_position;
    ctx.velocity.0 = original_velocity;

    // If this doesn't hit, our climb was actually going through geometry. Bail.
    let hit = hit?;
    if hit.normal1.y < ctx.cfg.min_walk_cos {
        return None;
    }

    Some(Ledge {
        height: ledge_height,
        top: hit.point1.y,
        wall: wall_normal,
    })
}

fn update_mantle_state(
    wish_velocity: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) {
    if ctx.state.crane_height_left.is_some() {
        ctx.state.mantle = None;
        return;
    }
    if ctx.state.mantle.is_some() {
        return;
    }

    let asked = ctx
        .input
        .mantled
        .as_ref()
        .is_some_and(|t| t.elapsed() <= ctx.cfg.mantle_input_buffer);
    if !asked && !catching(ctx) {
        return;
    }
    // A jump up off a ledge is on its way to the next: the one just left is not taken again.
    if ctx.state.last_ledge_jump.elapsed() < ctx.cfg.ledge_jump_regrab {
        return;
    }

    let Some((mantle_state, mantle_output)) =
        available_mantle_height(wish_velocity, time, move_and_slide, ctx)
    else {
        return;
    };

    ctx.input.craned = None;
    ctx.input.mantled = None;
    // Ensure we don't immediately jump on the surface if mantle and jump are bound to the same key
    ctx.input.jumped = None;

    ctx.state.mantle = Some(mantle_state);
    ctx.output.mantle = Some(mantle_output);
}

fn available_mantle_height(
    wish_velocity: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) -> Option<(MantleState, MantleOutput)> {
    let original_position = ctx.transform.translation;
    let original_velocity = ctx.velocity.0;

    let wish_dir = if let Ok(wish_dir) = Dir3::new(wish_velocity) {
        wish_dir
    } else if let Ok(fwd) = Dir3::new({
        let fwd = forward(ctx.state.orientation);
        vec3(fwd.x, 0.0, fwd.z)
    }) {
        fwd
    } else {
        return None;
    };

    ctx.velocity.y = 0.0;
    ground_accelerate(wish_velocity, ctx.cfg.acceleration_hz, time, ctx);
    ctx.velocity.y = 0.0;
    ctx.velocity.0 += ctx.state.platform_velocity;

    // Check wall
    let cast_dir = wish_dir;
    let cast_len = ctx.cfg.max_ledge_grab_distance;
    let Some(wall_hit) = cast_move(cast_dir * cast_len, move_and_slide, ctx) else {
        // nothing to move onto
        ctx.velocity.0 = original_velocity;
        return None;
    };
    let wall_normal = Dir3::new_unchecked(wall_hit.normal1);

    if (-wall_normal).dot(*wish_dir) < ctx.cfg.min_mantle_cos {
        ctx.velocity.0 = original_velocity;
        return None;
    }

    ctx.transform.translation += cast_dir * wall_hit.distance;
    depenetrate_character(move_and_slide, ctx);
    let wall_pos = ctx.transform.translation;

    // step up
    let cast_dir = Dir3::Y;
    let cast_len = ctx.cfg.mantle_height;

    let up_dist = cast_move_hands(cast_dir * cast_len, move_and_slide, ctx)
        .map(|hit| hit.distance)
        .unwrap_or(cast_len);
    ctx.transform.translation += cast_dir * up_dist;

    let radius = ctx.derived.radius(&ctx.state);
    let hand_to_wall_dist =
        radius + ctx.cfg.move_and_slide.skin_width + ctx.cfg.min_ledge_grab_space.half_size.z;
    // Move onto ledge (penetration explicitly allowed since the ledge can be below a wall)
    ctx.transform.translation += -wall_normal * hand_to_wall_dist;

    // Move down
    let cast_dir = Dir3::NEG_Y;
    let cast_len = up_dist;
    let Some(down_dist) =
        cast_move_hands(cast_dir * cast_len, move_and_slide, ctx).map(|hit| hit.distance)
    else {
        ctx.transform.translation = original_position;
        ctx.velocity.0 = original_velocity;
        return None;
    };

    let ledge_height = up_dist - down_dist;

    // Okay, we found a potential mantle!
    ctx.transform.translation = wall_pos;

    // step up, and a little over: hands cast forward at the very height the down cast stopped
    // at graze the ledge's top somewhere along the cast now and then, and the ledge reads as
    // having no room (a hang going along one found none every few steps).
    ctx.transform.translation.y += ledge_height + LANDING_CLEARANCE;

    // check the full mantle

    // make sure we have enough space to land
    let cast_dir = -wall_normal;
    let cast_len = hand_to_wall_dist;
    if cast_move_hands(cast_dir * cast_len, move_and_slide, ctx).is_some() {
        ctx.transform.translation = original_position;
        ctx.velocity.0 = original_velocity;
        return None;
    };
    ctx.transform.translation += cast_dir * cast_len;

    let cast_dir = Dir3::NEG_Y;
    let cast_len = ledge_height + LANDING_CLEARANCE;
    let hit = cast_move_hands(cast_dir * cast_len, move_and_slide, ctx);

    // Reset KCC from speculative mantle to actual current state
    ctx.transform.translation = original_position;
    ctx.velocity.0 = original_velocity;

    // If this doesn't hit, our mantle was actually going through geometry. Bail.
    let hit = hit?;
    if hit.normal1.y < ctx.cfg.min_walk_cos {
        return None;
    }

    let kcc_height = ctx.derived.pos_to_head_dist(&ctx.state);
    let mantle_height = ledge_height - kcc_height + ctx.cfg.climb_pull_up_height;

    if mantle_height < 0.0 {
        return None;
    }

    Some((
        MantleState {
            height_left: mantle_height,
            wall_normal,
        },
        MantleOutput {
            wall_normal,
            ledge_position: hit.point1,
            wall_entity: hit.entity,
        },
    ))
}

fn handle_climbdown(
    wish_velocity: Vec3,
    move_and_slide: &EnvironmentMoveAndSlide,
    time: &Time,
    ctx: &mut CtxItem,
) {
    if ctx.state.grounded.is_some() {
        return;
    }
    let Some(last_movement) = ctx.input.last_movement else {
        return;
    };
    // Backing off the edge, by the look. A character with no camera has no look to back away
    // from: whoever feeds it asks for the climb down only when it is meant.
    if ctx.cam.is_some() && last_movement.y >= 0.0 {
        return;
    }
    let Some(climbdown_time) = ctx.input.climbdown.clone() else {
        return;
    };
    // As long as the edge lets a body backing off over it (`keep_off_edge`): shorter, one let over
    // fell past the ledge.
    if climbdown_time.elapsed() > ctx.cfg.climbdown_input_buffer {
        return;
    }
    let original_position = ctx.transform.translation;
    // The tick the ground is lost, the body can still stand a skin's width over the edge it
    // backed off: lowered from there it starts inside the wall, and the probe for the ledge
    // reads nothing. Step clear of the edge first.
    if let Ok(away) = Dir3::new(vec3(wish_velocity.x, 0.0, wish_velocity.z)) {
        ctx.transform.translation += away * 2.0 * ctx.cfg.move_and_slide.skin_width;
    }
    // step down
    let cast_dir = Dir3::NEG_Y;
    let cast_len = ctx.cfg.crane_height;
    if cast_move(cast_dir * cast_len, move_and_slide, ctx).is_some() {
        ctx.transform.translation = original_position;
        return;
    };
    ctx.transform.translation += cast_dir * cast_len;

    let Some((mantle_state, mantle_output)) =
        available_mantle_height(-wish_velocity, time, move_and_slide, ctx)
    else {
        ctx.transform.translation = original_position;
        return;
    };

    ctx.input.craned = None;
    ctx.input.mantled = None;
    ctx.input.jumped = None;
    ctx.input.climbdown = None;

    ctx.state.mantle = Some(mantle_state);
    ctx.output.mantle = Some(mantle_output);
}

fn move_character(time: &Time, move_and_slide: &EnvironmentMoveAndSlide, ctx: &mut CtxItem) {
    let mut config = ctx.cfg.move_and_slide.clone();
    if let Some(grounded) = ctx.state.grounded {
        config.planes.push(Dir3::new_unchecked(grounded.normal1));
    }

    let out = move_and_slide.move_and_slide(
        ctx.derived.collider(&ctx.state),
        ctx.transform.translation,
        ctx.transform.rotation,
        ctx.velocity.0,
        time.delta(),
        &config,
        &ctx.cfg.filter,
        |hit| {
            ctx.output.touching_entities.push(hit.into());
            MoveAndSlideHitResponse::Accept
        },
    );
    let lost_velocity = (ctx.velocity.0 - out.projected_velocity).length();
    ctx.state.tac_velocity = ctx.state.tac_velocity * 0.99 + lost_velocity;
    ctx.transform.translation = out.position;
    ctx.velocity.0 = out.projected_velocity;
}

fn snap_to_ground(move_and_slide: &EnvironmentMoveAndSlide, ctx: &mut CtxItem) {
    let cast_dir = Vec3::Y;
    let cast_len = ctx.cfg.ground_distance;

    let hit = cast_move(cast_dir * cast_len, move_and_slide, ctx);
    let up_dist = hit.map(|h| h.distance).unwrap_or(cast_len);
    let start = ctx.transform.translation + cast_dir * up_dist;
    let cast_dir = Vec3::NEG_Y;
    let cast_len = up_dist + ctx.cfg.step_down_size;

    let orig_pos = ctx.transform.translation;

    ctx.transform.translation = start;
    let hit = cast_move(cast_dir * cast_len, move_and_slide, ctx);
    ctx.transform.translation = orig_pos;

    let Some(hit) = hit else {
        return;
    };
    if hit.intersects()
        || hit.normal1.y < ctx.cfg.min_walk_cos
        || hit.distance <= ctx.cfg.ground_distance
    {
        return;
    }
    let original_position = ctx.transform.translation;
    ctx.transform.translation = start + cast_dir * hit.distance;
    if original_position.y - ctx.transform.translation.y > ctx.cfg.step_down_detection_distance {
        ctx.state.last_step_down.reset();
    }
    depenetrate_character(move_and_slide, ctx);
}

/// The closest wall that faces as the one `held` does, within half a right angle: hung from in a
/// corner, the wall beside the ledge may be the nearer, and is not the one to climb.
fn held_wall_normal(
    held: Dir3,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &CtxItem,
) -> Option<(Vec3, Dir3)> {
    let mut closest_wall: Option<(ContactPoint, Dir3)> = None;
    move_and_slide.intersections(
        ctx.derived.collider(&ctx.state),
        ctx.transform.translation,
        ctx.transform.rotation,
        ctx.cfg.max_ledge_grab_distance + ctx.cfg.move_and_slide.skin_width,
        &ctx.cfg.filter,
        |_entity, contact_point, normal| {
            if normal.y.abs() < ctx.cfg.min_walk_cos
                && normal.dot(*held) > std::f32::consts::FRAC_1_SQRT_2
                && !closest_wall.is_some_and(|(p, _)| p.penetration < contact_point.penetration)
            {
                closest_wall = Some((*contact_point, normal));
            }
            true
        },
    );
    closest_wall.map(|(p, normal)| (p.point, normal))
}

fn update_grounded(
    move_and_slide: &EnvironmentMoveAndSlide,
    colliders: &Query<ColliderComponents>,
    time: &Time,
    ctx: &mut CtxItem,
) {
    if ctx.water.level > WaterLevel::Feet {
        set_grounded(None, colliders, time, ctx);
        return;
    }
    // TODO: reset surface friction here for some reason? something something water

    let y_vel = ctx.velocity.y;
    let moving_up = y_vel > 0.0;
    let mut moving_up_rapidly = y_vel > ctx.cfg.unground_speed;
    if moving_up_rapidly && ctx.state.grounded.is_some() {
        let ground_entity_y_vel = ctx.state.platform_velocity.y;
        moving_up_rapidly = (y_vel - ground_entity_y_vel) > ctx.cfg.unground_speed;
    }

    let is_on_ladder = false;
    if moving_up_rapidly || (moving_up && is_on_ladder) {
        set_grounded(None, colliders, time, ctx);
    } else {
        let cast_dir = Dir3::NEG_Y;
        let cast_dist = if ctx.state.platform_velocity.y < 0.0 {
            ctx.cfg.ground_distance - ctx.state.platform_velocity.y * time.delta_secs()
        } else {
            ctx.cfg.ground_distance
        };
        let hit = cast_move(cast_dir * cast_dist, move_and_slide, ctx);
        if let Some(hit) = hit
            && hit.normal1.y >= ctx.cfg.min_walk_cos
        {
            set_grounded(hit, colliders, time, ctx);
        } else {
            set_grounded(None, colliders, time, ctx);
        }
    }
    // TODO: fire ground changed event
}

#[must_use]
fn cast_move(
    movement: Vec3,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &CtxItem,
) -> Option<MoveHitData> {
    move_and_slide.cast_move(
        ctx.derived.collider(&ctx.state),
        ctx.transform.translation,
        ctx.transform.rotation,
        movement,
        ctx.cfg.move_and_slide.skin_width,
        &ctx.cfg.filter,
    )
}

#[must_use]
fn cast_move_hands(
    movement: Vec3,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &CtxItem,
) -> Option<MoveHitData> {
    move_and_slide.cast_move(
        &ctx.derived.hand_collider,
        ctx.transform.translation,
        ctx.transform.rotation,
        movement,
        ctx.cfg.move_and_slide.skin_width,
        &ctx.cfg.filter,
    )
}

fn set_grounded(
    new_ground: impl Into<Option<MoveHitData>>,
    colliders: &Query<ColliderComponents>,
    time: &Time,
    ctx: &mut CtxItem,
) {
    let new_ground = new_ground.into();
    let old_ground = ctx.state.grounded;

    if new_ground.is_none()
        && let Some(old_ground) = old_ground
        && let Ok(platform) = colliders.get(old_ground.entity)
    {
        calculate_platform_movement(old_ground.point1, &platform, time, ctx);
    } else if let Some(new_ground) = new_ground
        && let Ok(platform) = colliders.get(new_ground.entity)
    {
        calculate_platform_movement(new_ground.point1, &platform, time, ctx);
    }

    ctx.state.grounded = new_ground;
    if ctx.state.grounded.is_some() {
        ctx.state.mantle = None;
    }

    if ctx.state.grounded.is_some() {
        ctx.velocity.y = 0.0;
    }
}

fn calculate_platform_movement(
    ground: Vec3,
    platform: &ColliderComponentsReadOnlyItem,
    time: &Time,
    ctx: &mut CtxItem,
) {
    let platform_com = platform.com.map(|c| c.0).unwrap_or(Vec3::ZERO);
    let platform_lin_vel = platform.lin_vel.map(|v| v.0).unwrap_or(Vec3::ZERO);
    let platform_ang_vel = platform.ang_vel.map(|v| v.0).unwrap_or(Vec3::ZERO);

    let ground_com = (platform.rot.0 * platform_com) + platform.pos.0;
    let platform_transform = Transform::IDENTITY
        .with_translation(ground_com)
        .with_rotation(platform.rot.0);
    let next_platform_transform = Transform::IDENTITY
        .with_translation(ground_com + platform_lin_vel * time.delta_secs())
        .with_rotation(
            Quat::from_scaled_axis(platform_ang_vel * time.delta_secs()) * platform.rot.0,
        );
    let mut touch_point = ctx.transform.translation;
    touch_point.y = ground.y;

    let platform_movement = next_platform_transform.transform_point(
        platform_transform
            .compute_affine()
            .inverse()
            .transform_point3(touch_point),
    ) - touch_point;

    ctx.state.platform_velocity = platform_movement / time.delta_secs();
    ctx.state.platform_angular_velocity = platform_ang_vel;
}

fn friction(
    time: &Time,
    colliders: &Query<ColliderComponents>,
    rigid_bodies: &Query<RigidBodyComponents>,
    default_friction: &DefaultFriction,
    ctx: &mut CtxItem,
) {
    let speed = if ctx.state.grounded.is_some() {
        ctx.velocity.xz().length()
    } else if ctx.water.level > WaterLevel::Feet {
        ctx.velocity.length()
    } else {
        return;
    };
    if speed < 0.001 {
        return;
    }

    let mut drop = 0.0;
    let surface_friction = if let Some(grounded) = ctx.state.grounded.as_ref()
        && let Ok(ground) = colliders.get(grounded.entity)
    {
        if let Some(friction) = ground.friction {
            friction.dynamic_coefficient
        } else if let Some(friction) = rigid_bodies
            .get(ground.body.body)
            .ok()
            .and_then(|rb| rb.friction)
        {
            friction.dynamic_coefficient
        } else {
            default_friction.dynamic_coefficient
        }
    } else {
        Friction::default().dynamic_coefficient
    };

    let friction = ctx.cfg.friction_hz * surface_friction;
    let control = f32::max(speed, ctx.cfg.stop_speed);
    drop += control * friction * time.delta_secs();

    let mut new_speed = (speed - drop).max(0.0);
    if new_speed != speed {
        new_speed /= speed;
        ctx.velocity.0 *= new_speed;
    }
}

fn handle_tac(
    wish_velocity: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) -> Option<Vec3> {
    if ctx.state.mantle.is_some() {
        return None;
    }
    let tac_time = ctx.input.tac.clone()?;
    if tac_time.elapsed() > ctx.cfg.tac_input_buffer {
        return None;
    }
    if wish_velocity.length_squared() < 0.1 || ctx.state.last_tac.elapsed() < ctx.cfg.tac_cooldown {
        return None;
    }
    let normal = if let Some(hit) =
        cast_move(ctx.velocity.0 * time.delta_secs(), move_and_slide, ctx)
    {
        hit.normal1
    } else if let Some(hit) = cast_move(wish_velocity * time.delta_secs(), move_and_slide, ctx) {
        hit.normal1
    } else {
        // No wall to tic tac off of, we're in free-fall.
        return None;
    };
    // Don't tac off of ceilings/overhangs
    if normal.y < -0.01 {
        return None;
    }
    let wish_unit = wish_velocity.normalize();
    let wish_dot = wish_unit.dot(normal);
    if -wish_dot > ctx.cfg.max_tac_cos {
        return None;
    }
    // Cancel velocity that would be lost to move_and_slide if tac is buffered
    let vel_dot = ctx.velocity.0.dot(normal).min(0.0);
    ctx.velocity.0 -= vel_dot * normal;
    let groundedness = ctx.state.tac_velocity.max(vel_dot).min(1.0);
    ctx.state.tac_velocity = 0.0;
    let flat_normal = Vec3::new(normal.x, 0.0, normal.z);
    let tac_wish = wish_unit - (wish_dot.min(0.0) - 1.0) * flat_normal;
    let tac_dir = (Vec3::Y * ctx.cfg.tac_jump_factor + tac_wish).normalize();
    Some(tac_dir * groundedness * ctx.cfg.tac_power)
}

fn handle_ledge_jump_dir(
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) -> Option<Vec3> {
    if ctx.state.mantle.is_none()
        || ctx
            .input
            .mantled
            .as_ref()
            .is_some_and(|m| m.elapsed() < ctx.cfg.mantle_input_buffer)
        || ctx.input.jumped.is_none()
    {
        return None;
    }
    // Up and over the ledge, or let go of it: by the look and the forward input with a camera,
    // and without one by the move against the wall hung from (away from it lets go).
    let wall = match (ctx.cam, ctx.state.mantle.as_ref()) {
        (None, Some(held)) => held_wall_normal(held.wall_normal, move_and_slide, ctx),
        _ => None,
    };
    let (flat_fwd, over) = match wall {
        Some((_, normal)) => {
            let into = Dir3::new(-vec3(normal.x, 0.0, normal.z)).ok()?;
            let wish = calculate_wish_velocity(ctx);
            (into, wish.dot(*into) >= -0.01)
        }
        None => {
            let fwd = forward(ctx.state.orientation);
            (
                Dir3::new(vec3(fwd.x, 0.0, fwd.z)).ok()?,
                ctx.input.last_movement.unwrap_or_default().y >= 0.0,
            )
        }
    };
    let tac_dir = if over {
        Dir3::new(Vec3::Y * ctx.cfg.ledge_jump_factor + *flat_fwd).ok()?
    } else {
        Dir3::NEG_Y
    };
    ctx.state.mantle = None;
    if over {
        ctx.state.last_ledge_jump.reset();
    }
    Some(tac_dir * ctx.cfg.ledge_jump_power)
}

fn handle_jump(
    wish_velocity: Vec3,
    time: &Time,
    colliders: &Query<ColliderComponents>,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) {
    // Handle tic tacs when we're in the air beyond coyote-time.
    let jumpdir =
        if ctx.state.grounded.is_none() && ctx.state.last_ground.elapsed() > ctx.cfg.coyote_time {
            if let Some(tac_dir) = handle_tac(wish_velocity, time, move_and_slide, ctx) {
                tac_dir
            } else if let Some(ledge_jump_dir) = handle_ledge_jump_dir(move_and_slide, ctx) {
                ledge_jump_dir
            } else {
                return;
            }
        } else {
            let Some(jump_time) = ctx.input.jumped.clone() else {
                return;
            };
            if jump_time.elapsed() > ctx.cfg.jump_input_buffer {
                return;
            }
            if ctx.state.wall_run.is_none() {
                ctx.state.wall_run = wall_run_ahead(wish_velocity, time, move_and_slide, ctx);
            }
            // Held at an edge: the jump leaves with the run it was making, however long into
            // the hold it is pressed (the hold has turned the move along the edge and slowed
            // it, and a jump 8 frames in left with that and fell short of a 1.5 m gap).
            if ctx.state.edge_held.is_some() {
                let run = ctx.state.edge_velocity + ctx.state.platform_velocity;
                ctx.velocity.x = run.x;
                ctx.velocity.z = run.z;
            }
            ctx.state.edge_held = None;
            ctx.state.jumped_from =
                Some(ctx.transform.translation.y + ctx.derived.pos_to_feet_dist(&ctx.state));
            set_grounded(None, colliders, time, ctx);
            // set last_ground to coyote time to make it not jump again after jumping ungrounds us
            ctx.state.last_ground.set_elapsed(ctx.cfg.coyote_time);
            Vec3::Y
        };
    // A run up a wall is a jump as high as its ledge asks, and only the jump it was asked with.
    let jump_height = match ctx.state.wall_run.take() {
        Some(height) if jumpdir == Vec3::Y => {
            ctx.state.last_wall_run.reset();
            height
        }
        _ => ctx.cfg.jump_height,
    };
    ctx.state.last_tac.reset();

    ctx.input.jumped = None;
    ctx.input.tac = None;

    // TODO: read ground's jump factor
    let ground_factor = 1.0;
    // d = 0.5 * g * t^2		- distance traveled with linear accel
    // t = sqrt(2.0 * 45 / g)	- how long to fall 45 units
    // v = g * t				- velocity at the end (just invert it to jump up that high)
    // v = g * sqrt(2.0 * 45 / g )
    // v^2 = g * g * 2.0 * 45 / g
    // v = sqrt( g * 2.0 * 45 )
    let fl_mul = (2.0 * ctx.cfg.gravity * jump_height).sqrt();
    ctx.velocity.0 += jumpdir * ground_factor * fl_mul + Vec3::Y * ctx.state.platform_velocity.y;
    if let Some(crane_input) = ctx.input.craned.as_mut() {
        crane_input
            .tick((ctx.cfg.crane_input_buffer - ctx.cfg.jump_crane_chain_time).max(Duration::ZERO));
    }

    // TODO: Trigger jump event
}

/// How far ahead of a jump a wall is still run up (m): the last strides of the run.
const WALL_RUN_AHEAD: f32 = 2.0;

/// The jump a character leaving the ground makes at a wall ahead whose ledge is over a jump's
/// reach and within a wall run's, coming at it fast enough: as high as the catch at the ledge
/// needs.
fn wall_run_ahead(
    wish_velocity: Vec3,
    time: &Time,
    move_and_slide: &EnvironmentMoveAndSlide,
    ctx: &mut CtxItem,
) -> Option<f32> {
    if ctx.cfg.wall_run_height <= 0.0 {
        return None;
    }
    let into = Dir3::new(vec3(wish_velocity.x, 0.0, wish_velocity.z)).ok()?;
    if ctx.velocity.0.dot(*into) < ctx.cfg.wall_run_speed {
        return None;
    }
    let wall = cast_move(into * WALL_RUN_AHEAD, move_and_slide, ctx)?;
    let body = ctx.derived.pos_to_head_dist(&ctx.state) - ctx.derived.pos_to_feet_dist(&ctx.state);
    let reach = ctx.cfg.jump_height + body;
    let from = ctx.transform.translation;
    ctx.transform.translation += into * wall.distance;
    let ledge = |ctx: &mut CtxItem, height: f32| {
        available_ledge_height(
            wish_velocity,
            ctx.cfg.min_crane_ledge_space,
            ctx.cfg.min_crane_cos,
            height,
            time,
            move_and_slide,
            ctx,
        )
    };
    let jump = match ledge(ctx, reach) {
        Some(_) => None,
        None => ledge(ctx, reach + ctx.cfg.wall_run_height).map(|ledge| {
            (ledge.height - body + WALL_RUN_OVER).clamp(
                ctx.cfg.jump_height,
                ctx.cfg.jump_height + ctx.cfg.wall_run_height,
            )
        }),
    };
    ctx.transform.translation = from;
    jump
}

fn start_gravity(time: &Time, ctx: &mut CtxItem) {
    ctx.velocity.y += (ctx.state.platform_velocity.y - ctx.cfg.gravity * 0.5) * time.delta_secs();
    ctx.state.platform_velocity.y = 0.0;

    validate_velocity(ctx);
}

fn finish_gravity(time: &Time, ctx: &mut CtxItem) {
    ctx.velocity.y -= ctx.cfg.gravity * 0.5 * time.delta_secs();
    validate_velocity(ctx);
}

fn validate_velocity(ctx: &mut CtxItem) {
    for i in 0..3 {
        if !ctx.velocity[i].is_finite() {
            warn!(
                "velocity[{i}] is not finite: {}, setting to 0",
                ctx.velocity[i]
            );
            ctx.velocity[i] = 0.0;
        }
    }
    ctx.velocity.0 = ctx.velocity.clamp_length(0.0, ctx.cfg.max_speed);
}

#[must_use]
fn calculate_wish_velocity(ctx: &CtxItem) -> Vec3 {
    let movement = ctx.input.last_movement.unwrap_or_default();
    let mut forward = forward(ctx.state.orientation);
    forward.y = 0.0;
    forward = forward.normalize_or_zero();
    let mut right = right(ctx.state.orientation);
    right.y = 0.0;
    right = right.normalize_or_zero();

    let wish_vel = movement.y * forward + movement.x * right;
    // Preserve input magnitude (clamped to 1.0) for variable speed (gamepad analog, backpedal, etc.)
    let magnitude = wish_vel.length().min(1.0);
    let wish_dir = wish_vel.normalize_or_zero();

    // clamp the speed lower if ducking
    let speed = if ctx.state.crouching {
        ctx.cfg.speed * ctx.cfg.crouch_speed_scale
    } else {
        ctx.cfg.speed
    };
    wish_dir * speed * magnitude
}

#[must_use]
fn calculate_3d_wish_velocity(ctx: &CtxItem) -> Vec3 {
    let movement = ctx.input.last_movement.unwrap_or_default();
    let forward = forward(ctx.state.orientation);
    let right = right(ctx.state.orientation);

    let wish_vel = movement.y * forward + movement.x * right;
    // Preserve input magnitude (clamped to 1.0) for variable speed
    let magnitude = wish_vel.length().min(1.0);
    let wish_dir = wish_vel.normalize_or_zero();

    // clamp the speed lower if ducking
    let speed = if ctx.state.crouching {
        ctx.cfg.speed * ctx.cfg.crouch_speed_scale
    } else {
        ctx.cfg.speed
    };
    wish_dir * speed * magnitude
}

fn handle_crouching(
    move_and_slide: &EnvironmentMoveAndSlide,
    waters: &Query<Entity>,
    ctx: &mut CtxItem,
) {
    if ctx.input.crouched {
        ctx.state.crouching = true;
    } else if ctx.state.crouching {
        // try to stand up
        ctx.state.crouching = false;
        let is_intersecting = is_intersecting(move_and_slide, waters, ctx);
        ctx.state.crouching = is_intersecting;
    }
}

#[must_use]
fn is_intersecting(
    move_and_slide: &EnvironmentMoveAndSlide,
    waters: &Query<Entity>,
    ctx: &CtxItem,
) -> bool {
    let mut intersecting = false;
    // No need to worry about skin width, depenetration will take care of it.
    // If we used skin width, we could not stand up if we are closer than skin width to the ground,
    // which happens when going under a slope.
    move_and_slide.spatial_query.shape_intersections_callback(
        ctx.derived.collider(&ctx.state),
        ctx.transform.translation,
        ctx.transform.rotation,
        &ctx.cfg.filter,
        |e| {
            if waters.contains(e) {
                return true;
            }
            intersecting = true;
            false
        },
    );
    intersecting
}

// TODO: this should rotate the KCC, not the cams. The cams can then inherit that rotation inside the camera controller module.
fn spin_cams(
    kccs: Query<Ctx>,
    mut cams: Query<&mut Transform, Without<CharacterController>>,
    time: Res<Time>,
) {
    for ctx in &kccs {
        if ctx.state.grounded.is_some()
            && let Some(mut cam) = ctx.cam.and_then(|cam| cams.get_mut(cam.get()).ok())
        {
            cam.rotate_axis(
                Dir3::Y,
                ctx.state.platform_angular_velocity.y * time.delta_secs(),
            );
        }
    }
}

/// Convenience for getting the forward vector corresponding to an orientation.
#[must_use]
pub(crate) fn forward(orientation: Quat) -> Vec3 {
    orientation * Vec3::NEG_Z
}

/// Convenience for getting the right vector corresponding to an orientation.
#[must_use]
pub(crate) fn right(orientation: Quat) -> Vec3 {
    orientation * Vec3::X
}
