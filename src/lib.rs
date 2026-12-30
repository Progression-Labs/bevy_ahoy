#![doc = include_str!("../readme.md")]

/// Everything you need to get started with `bevy_ahoy`
pub mod prelude {
    pub(crate) use {
        avian3d::prelude::*,
        bevy_app::prelude::*,
        bevy_derive::{Deref, DerefMut},
        bevy_ecs::prelude::*,
        bevy_enhanced_input::prelude::*,
        bevy_math::prelude::*,
        bevy_reflect::prelude::*,
        bevy_shape::prelude::*,
        bevy_time::prelude::*,
        bevy_transform::prelude::*,
        bevy_utils::prelude::*,
    };

    pub use crate::{
        AhoyPlugin, AhoySystems, Carried, CharacterController, Frozen,
        camera::{CharacterControllerCamera, CharacterControllerCameraOf},
        input::{
            Climbdown, Crane, Crouch, GlobalMovement, Jump, Mantle, Movement, RotateCamera, SwimUp,
            Tac, YankCamera,
        },
        water::{Water, WaterLevel, WaterState},
    };
    #[cfg(feature = "pickup")]
    pub use crate::{
        PickupConfig,
        input::{DropObject, PullObject, ThrowObject},
        pickup,
    };
}

use crate::{input::AccumulatedInput, prelude::*};
#[cfg(feature = "pickup")]
use avian_pickup::AvianPickupPlugin;
#[cfg(feature = "pickup")]
pub use avian_pickup::{
    self as pickup,
    prelude::{
        AvianPickupActor as PickupConfig, AvianPickupActorHoldConfig as PickupHoldConfig,
        AvianPickupActorPullConfig as PickupPullConfig,
        AvianPickupActorThrowConfig as PickupThrowConfig,
    },
};
use avian3d::{
    character_controller::move_and_slide::MoveHitData,
    parry::shape::{Capsule, SharedShape},
};
use bevy_ecs::{
    intern::Interned, lifecycle::HookContext, relationship::RelationshipSourceCollection as _,
    schedule::ScheduleLabel, world::DeferredWorld,
};
use bevy_time::Stopwatch;
use core::time::Duration;
use std::sync::Arc;

pub mod camera;
mod dynamics;
mod fixed_update_utils;
pub mod input;
mod kcc;
mod ledge;
#[cfg(feature = "pickup")]
mod pickup_glue;
mod water;

pub use kcc::wish_velocity;
pub use ledge::ledge_taken;

/// Also requires you to add [`PhysicsPlugins`] and [`EnhancedInputPlugin`] to work properly.
pub struct AhoyPlugin {
    schedule: Interned<dyn ScheduleLabel>,
}

impl AhoyPlugin {
    /// Create a new plugin in the given schedule. The default is [`FixedPostUpdate`].
    pub fn new(schedule: impl ScheduleLabel) -> Self {
        Self {
            schedule: schedule.intern(),
        }
    }
}

impl Default for AhoyPlugin {
    fn default() -> Self {
        Self {
            schedule: FixedPostUpdate.intern(),
        }
    }
}

impl Plugin for AhoyPlugin {
    fn build(&self, app: &mut App) {
        app.configure_sets(
            self.schedule,
            (
                AhoySystems::MoveCharacters,
                AhoySystems::ApplyForcesToDynamicRigidBodies,
            )
                .chain()
                .before(PhysicsSystems::First),
        )
        .add_plugins((
            camera::plugin,
            input::plugin,
            kcc::plugin(self.schedule),
            water::plugin,
            fixed_update_utils::plugin,
            dynamics::plugin(self.schedule),
        ));
        #[cfg(feature = "pickup")]
        app.add_plugins((pickup_glue::plugin, AvianPickupPlugin::default()));
    }
}

/// System set used by all systems of `bevy_ahoy`.
#[derive(SystemSet, Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum AhoySystems {
    MoveCharacters,
    ApplyForcesToDynamicRigidBodies,
}

/// A character the controller leaves alone (no gravity, input or depenetration), for whatever
/// holds it in place (a seat, a ladder, a cutscene); that owns its `Transform` meanwhile.
#[derive(Component, Clone, Copy, Default, Reflect, Debug)]
#[reflect(Component, Default)]
pub struct Frozen;

/// A character carried along a path by whoever moves it (a vault over a rail, a slide down a
/// line, a body that walks itself and takes its capsule along): each tick the controller sweeps
/// it to [`Carried::to`] through move-and-slide against its environment, as it does its own
/// moves, and clears it. Nothing else moves it meanwhile: no gravity, input, step or
/// climb, but a step up a riser it meets when it [`Carried::steps`]. So a carry never puts the capsule
/// inside anything: what it meets stops it, and what was left of the delta is
/// [`Carried::blocked`].
#[derive(Component, Clone, Copy, Default, Reflect, Debug)]
#[reflect(Component, Default)]
pub struct Carried {
    /// Where the carry has the character next, in its parent's frame: the next tick sweeps it
    /// there from where it is (its own place, not the Transform avian eases for the eye between
    /// ticks) and clears it. `Some` is a step not made yet.
    pub to: Option<Vec3>,
    /// Whether a riser the sweep stops against is stepped up, as a walk takes it (a body that
    /// walks itself); a vault or a slide is stopped by it.
    pub steps: bool,
    /// What of the last step the sweep could not make (m): zero when nothing was in the way.
    pub blocked: Vec3,
    /// Whether the last sweep was stopped: short of its step by more than a sweep's own skin
    /// leaves it. Whoever carries the character ends the move there.
    pub stopped: bool,
    /// Whether the character stands on walkable ground after the last sweep.
    pub grounded: bool,
}

#[derive(Component, Clone, Reflect, Debug)]
#[reflect(Component)]
#[require(
    AccumulatedInput,
    CharacterControllerState,
    CharacterControllerDerivedProps,
    CharacterControllerOutput,
    TranslationInterpolation,
    RigidBody = RigidBody::Kinematic,
    WaterState,
    CustomPositionIntegration,
    Transform,
    SpeculativeCcd::ZERO,
    CollidingEntities,
)]
#[component(on_add=CharacterController::on_add)]
pub struct CharacterController {
    pub crouch_height: f32,
    pub filter: SpatialQueryFilter,
    pub standing_view_height: f32,
    pub crouch_view_height: f32,
    pub ground_distance: f32,
    pub step_down_detection_distance: f32,
    pub min_walk_cos: f32,
    pub stop_speed: f32,
    pub friction_hz: f32,
    pub acceleration_hz: f32,
    pub air_acceleration_hz: f32,
    pub water_acceleration_hz: f32,
    pub water_slowdown: f32,
    pub gravity: f32,
    pub water_gravity: f32,
    pub step_size: f32,
    /// How far below its feet a character walking on the ground is kept on it (m): a drop this
    /// deep under the next stride is snapped down, not fallen. Apart from [`Self::step_size`]:
    /// how high a body steps up and how far it steps down are not the same height.
    pub step_down_size: f32,
    pub crane_height: f32,
    pub crouch_speed_scale: f32,
    pub speed: f32,
    pub air_speed: f32,
    pub move_and_slide: MoveAndSlideConfig,
    pub max_speed: f32,
    /// The fastest over the ground (m/s) a character is taken by what is too steep to stand on
    /// ([`Self::min_walk_cos`]) as it slides or falls down it. One that comes onto it faster keeps
    /// what it had and gains none. Without a limit nothing holds such a slide, and it goes ever
    /// faster to the foot of the slope. Infinite is no limit.
    pub slide_speed: f32,
    pub jump_height: f32,
    pub tac_power: f32,
    pub tac_jump_factor: f32,
    pub tac_input_buffer: Duration,
    pub ledge_jump_power: f32,
    pub ledge_jump_factor: f32,
    pub max_tac_cos: f32,
    pub max_air_wish_speed: f32,
    pub tac_cooldown: Duration,
    pub unground_speed: f32,
    pub coyote_time: Duration,
    pub jump_input_buffer: Duration,
    pub jump_crane_chain_time: Duration,
    pub crane_input_buffer: Duration,
    pub mantle_input_buffer: Duration,
    pub climbdown_input_buffer: Duration,
    pub min_step_ledge_space: f32,
    pub min_crane_ledge_space: f32,
    pub min_mantle_ledge_space: f32,
    pub mantle_height: f32,
    pub min_crane_cos: f32,
    pub min_mantle_cos: f32,
    pub crane_speed: f32,
    pub mantle_speed: f32,
    pub min_ledge_grab_space: Cuboid,
    pub climb_pull_up_height: f32,
    pub max_ledge_grab_distance: f32,
    pub climb_reverse_sin: f32,
    pub climb_sensitivity: f32,
    /// How fast a hanging character goes sideways along its ledge (m/s): its move along the wall
    /// takes it hand over hand while the ledge goes on. Zero keeps a hang where it is.
    pub shimmy_speed: f32,
    /// How much higher than a jump a run at a wall takes a character (m): the steps it takes up
    /// the wall. A crane held at a wall whose ledge is over a jump's reach but within this much
    /// more is run up to, when the character comes at it at [`Self::wall_run_speed`] or faster.
    /// Zero is no wall run.
    pub wall_run_height: f32,
    /// The slowest approach, into the wall, a wall run is made from (m/s).
    pub wall_run_speed: f32,
    /// How long after a jump up off a ledge no ledge is taken hold of: the rise that carries
    /// the hands past the one just left, to the next hold up. Zero takes hold at once.
    pub ledge_jump_regrab: Duration,
    /// The deepest drop a walk goes over an edge into (m). A ground move that would leave the
    /// character over a deeper one is held at the edge, sliding along it where the move runs
    /// along it; a move held into the drop for [`Self::edge_hang_after`] climbs down over the
    /// edge into a hang, and a climb down asked for (backing off) goes at once. A jump is not a
    /// walk and is never held. `None` walks off any edge.
    pub safe_drop: Option<f32>,
    /// How long a move is held into a drop at an edge before it climbs down over it.
    pub edge_hang_after: Duration,
    /// The tallest obstacle a run goes over on its own (m), when its input lets it
    /// ([`AccumulatedInput::parkour`]): a wall over [`Self::step_size`] and up to this high with
    /// room to land on its top is climbed at the run's pace, the lift timed to end as the run
    /// reaches the face, and the run goes on over the top with its speed. Zero (or anything at
    /// or under the step) is none.
    pub run_over_height: f32,
    /// The slowest approach, into the obstacle, a run goes over it from (m/s): slower, the move
    /// stops at it as a walk does.
    pub run_over_speed: f32,
    /// Whether a ledge is caught in the air after the character's own jump while the move is
    /// into its wall and the input lets it ([`AccumulatedInput::parkour`]), as though the crane
    /// and mantle were asked: a running jump a little short of a ledge goes up onto it instead
    /// of sliding down its face. Falls, drops and dives are never caught so.
    pub catch_after_jump: bool,
}

impl Default for CharacterController {
    fn default() -> Self {
        Self {
            crouch_height: 1.3,
            filter: SpatialQueryFilter::default(),
            standing_view_height: 1.7,
            crouch_view_height: 1.2,
            ground_distance: 0.05,
            min_walk_cos: 40.0_f32.to_radians().cos(),
            stop_speed: 2.54,
            friction_hz: 12.0,
            acceleration_hz: 8.0,
            air_acceleration_hz: 12.0,
            water_acceleration_hz: 12.0,
            water_slowdown: 0.6,
            gravity: 29.0,
            water_gravity: 2.4,
            step_size: 0.7,
            step_down_size: 0.7,
            crouch_speed_scale: 1.0 / 3.0,
            speed: 12.0,
            air_speed: 1.5,
            move_and_slide: MoveAndSlideConfig {
                skin_width: 0.015,
                ..default()
            },
            max_speed: 100.0,
            slide_speed: f32::INFINITY,
            jump_height: 1.8,
            tac_power: 0.755,
            tac_jump_factor: 1.0,
            ledge_jump_power: 1.5,
            ledge_jump_factor: 0.8,
            tac_input_buffer: Duration::from_millis(150),
            max_tac_cos: 40.0_f32.to_radians().cos(),
            max_air_wish_speed: 0.76,
            tac_cooldown: Duration::from_millis(300),
            unground_speed: 10.0,
            step_down_detection_distance: 0.2,
            min_crane_cos: 50.0_f32.to_radians().cos(),
            min_mantle_cos: 50.0_f32.to_radians().cos(),
            min_step_ledge_space: 0.2,
            min_crane_ledge_space: 0.35,
            min_mantle_ledge_space: 0.5,
            coyote_time: Duration::from_millis(100),
            jump_input_buffer: Duration::from_millis(150),
            jump_crane_chain_time: Duration::from_millis(140),
            crane_input_buffer: Duration::from_millis(200),
            mantle_input_buffer: Duration::from_millis(50),
            climbdown_input_buffer: Duration::from_millis(150),
            crane_height: 1.5,
            mantle_height: 1.0,
            crane_speed: 11.0,
            mantle_speed: 5.0,
            min_ledge_grab_space: Cuboid::new(0.2, 0.1, 0.2),
            climb_pull_up_height: 0.3,
            max_ledge_grab_distance: 0.3,
            climb_reverse_sin: 40.0_f32.to_radians().sin(),
            climb_sensitivity: 2.5,
            shimmy_speed: 0.0,
            wall_run_height: 0.0,
            wall_run_speed: 0.0,
            ledge_jump_regrab: Duration::ZERO,
            safe_drop: None,
            edge_hang_after: Duration::from_millis(500),
            run_over_height: 0.0,
            run_over_speed: 0.0,
            catch_after_jump: false,
        }
    }
}

impl CharacterController {
    pub fn on_add(mut world: DeferredWorld, ctx: HookContext) {
        let has_collider = world.entity(ctx.entity).contains::<Collider>();

        if has_collider {
            let entity = ctx.entity;
            world.commands().queue(move |world: &mut World| {
                world.run_system_cached_with(setup_collider, entity)
            });
        } else {
            world
                .commands()
                .entity(ctx.entity)
                .observe(on_insert_collider);
        }
    }
}

fn on_insert_collider(trigger: On<Insert<Collider>>, mut commands: Commands) {
    commands.run_system_cached_with(setup_collider, trigger.entity);
}

fn setup_collider(
    In(entity): In<Entity>,
    mut kcc: Query<(
        &mut CharacterController,
        &mut CharacterControllerDerivedProps,
        &Collider,
    )>,
) {
    let Ok((mut cfg, mut derived, collider)) = kcc.get_mut(entity) else {
        return;
    };
    cfg.filter.excluded_entities.add(entity);

    let standing_aabb = collider.aabb(default(), Rotation::default(), 0.0);
    let standing_height = standing_aabb.max.y - standing_aabb.min.y;

    derived.standing_collider = collider.clone();

    let frac = cfg.crouch_height / standing_height;

    let mut crouching_collider = Collider::from(SharedShape(Arc::from(
        derived.standing_collider.shape().clone_dyn(),
    )));

    if crouching_collider.shape().as_capsule().is_some() {
        let capsule = crouching_collider
            .shape_mut()
            .make_mut()
            .as_capsule_mut()
            .unwrap();
        let radius = capsule.radius;
        let new_height = (cfg.crouch_height - radius).max(0.0);
        *capsule = Capsule::new_y(new_height / 2.0, radius);
    } else {
        // note: well-behaved shapes like cylinders and cuboids will not actually subdivide when scaled, yay
        crouching_collider.set_scale(vec3(1.0, frac, 1.0), 16);
    }

    derived.crouching_collider = Collider::compound(vec![(
        Vec3::Y * (cfg.crouch_height - standing_height) / 2.0,
        Rotation::default(),
        crouching_collider,
    )]);

    derived.hand_collider = Collider::from(cfg.min_ledge_grab_space);
}

#[derive(Component, Clone, Reflect, Debug)]
#[reflect(Component)]
pub struct CharacterControllerState {
    pub orientation: Quat,
    /// The velocity of the platform that the character is standing on (or has recently jumped off
    /// of).
    pub platform_velocity: Vec3,
    /// The angular velocity of the platform that the character is standing on (or has recently
    /// jumped off of).
    pub platform_angular_velocity: Vec3,
    pub grounded: Option<MoveHitData>,
    pub crouching: bool,
    pub tac_velocity: f32,
    pub last_ground: Stopwatch,
    pub last_tac: Stopwatch,
    pub last_step_up: Stopwatch,
    pub last_step_down: Stopwatch,
    pub crane_height_left: Option<f32>,
    /// The ledge the character is on, while a crane or a mantle is in progress (the frame `Transform`
    /// is in). Read it rather than working it out from [`Self::crane_height_left`] or
    /// [`MantleState::height_left`], or from where the character is: a ledge is taken a little before
    /// its wall is met.
    pub ledge: Option<HeldLedge>,
    /// A run up a wall is asked for: how high the jump at it goes (m), taken by the jump.
    pub wall_run: Option<f32>,
    /// Since the last run up a wall left the ground.
    pub last_wall_run: Stopwatch,
    /// Since the last jump up off a ledge.
    pub last_ledge_jump: Stopwatch,
    /// How long a move has been held at an edge over a drop deeper than
    /// [`CharacterController::safe_drop`], if it is.
    pub edge_held: Option<Duration>,
    /// The ground velocity the character had as it was first held at an edge: a jump while the
    /// hold goes on leaves with it, so a press late at a run's take-off still leaps.
    pub edge_velocity: Vec3,
    /// A move held into a drop long enough to go over it: it walks off on its next moves, and
    /// climbs down as it leaves the ground.
    pub edge_released: bool,
    /// The crane in progress is a run going over an obstacle: how fast it lifts (m/s), and the
    /// run's own move goes on toward the face while it does.
    pub run_over: Option<f32>,
    /// In the air from the character's own jump off the ground, since it last stood: the height
    /// of its soles as it left (m), so a ledge caught unasked is one the jump could have reached.
    pub jumped_from: Option<f32>,
    /// Where a character in the air has stayed within [`WEDGED_WITHIN`] of, and how long: held up by
    /// faces too steep to stand on (a crevice, the gap between a basin's wall and a bowl). Past
    /// [`WEDGED_AFTER`] what holds it up is its ground, so it can jump out.
    pub wedged: Option<(Vec3, Duration)>,
    /// The current state of the mantle, if a mantle is in progress.
    ///
    /// This is [`None`] if a mantle is not in progress.
    pub mantle: Option<MantleState>,
}

/// How long a character in the air goes nowhere before what holds it up counts as its ground.
/// What it buys: a way out of any crevice. What it costs: that long in one before a jump.
pub const WEDGED_AFTER: Duration = Duration::from_millis(200);
/// How little a character that goes nowhere moves meanwhile (m): pushed at a face it creeps up
/// it 5 cm a second. The top of a jump passes through this in 0.14 s at most.
pub const WEDGED_WITHIN: f32 = 0.03;

impl Default for CharacterControllerState {
    fn default() -> Self {
        Self {
            platform_velocity: Vec3::ZERO,
            platform_angular_velocity: Vec3::ZERO,
            orientation: Quat::IDENTITY,
            grounded: None,
            crouching: false,
            tac_velocity: 0.0,
            last_ground: max_stopwatch(),
            last_tac: max_stopwatch(),
            last_step_up: max_stopwatch(),
            last_step_down: max_stopwatch(),
            crane_height_left: None,
            ledge: None,
            wall_run: None,
            last_wall_run: max_stopwatch(),
            last_ledge_jump: max_stopwatch(),
            edge_held: None,
            edge_velocity: Vec3::ZERO,
            edge_released: false,
            run_over: None,
            jumped_from: None,
            wedged: None,
            mantle: None,
        }
    }
}

/// A ledge a character is on, or would take.
#[derive(Clone, Copy, Reflect, Debug, PartialEq)]
pub struct HeldLedge {
    /// The point of its edge in front of the character: on the wall's face, at the top's height.
    pub edge: Vec3,
    /// The wall's normal over the ground, out of the wall.
    pub wall: Vec3,
}

/// The state of a mantle in progress.
#[derive(Clone, Reflect, Debug)]
pub struct MantleState {
    pub height_left: f32,
    /// How far the ledge's top is over where the character's place ends the climb (m).
    pub top_over: f32,
    /// The normal of the wall whose ledge is held: in a corner another may be nearer.
    pub wall_normal: Dir3,
}

fn max_stopwatch() -> Stopwatch {
    let mut watch = Stopwatch::new();
    watch.set_elapsed(Duration::MAX);
    watch
}

/// Properties derived for a [`CharacterController`] that are constant for a character.
#[derive(Component, Clone, Debug, Default)]
pub struct CharacterControllerDerivedProps {
    /// The collider for the primary movement used when the character is standing.
    pub standing_collider: Collider,
    /// The collider for the primary movement used when the character is crouching.
    pub crouching_collider: Collider,
    /// The collider representing the hands for mantling.
    pub hand_collider: Collider,
}

impl CharacterControllerState {
    /// Whether the character is held up in the air by what is no floor ([`Self::wedged`]).
    pub fn is_wedged(&self) -> bool {
        self.wedged.is_some_and(|(_, held)| held >= WEDGED_AFTER)
    }
}

impl CharacterControllerDerivedProps {
    pub fn collider(&self, state: &CharacterControllerState) -> &Collider {
        if state.crouching {
            &self.crouching_collider
        } else {
            &self.standing_collider
        }
    }

    pub fn pos_to_head_dist(&self, state: &CharacterControllerState) -> f32 {
        self.collider(state)
            .shape_scaled()
            .compute_local_aabb()
            .maxs
            .y
    }

    pub fn pos_to_feet_dist(&self, state: &CharacterControllerState) -> f32 {
        self.collider(state)
            .shape_scaled()
            .compute_local_aabb()
            .mins
            .y
    }

    pub fn radius(&self, state: &CharacterControllerState) -> f32 {
        match self.collider(state).shape_scaled().as_typed_shape() {
            avian3d::parry::shape::TypedShape::Ball(ball) => ball.radius,
            avian3d::parry::shape::TypedShape::Cuboid(cuboid) => cuboid.half_extents.max_element(),
            avian3d::parry::shape::TypedShape::Capsule(capsule) => capsule.radius,
            avian3d::parry::shape::TypedShape::Segment(segment) => segment.length() / 2.0,
            avian3d::parry::shape::TypedShape::Triangle(triangle) => triangle.circumcircle().1,
            avian3d::parry::shape::TypedShape::Voxels(voxels) => {
                voxels.local_bounding_sphere().radius()
            }
            avian3d::parry::shape::TypedShape::TriMesh(tri_mesh) => {
                tri_mesh.local_bounding_sphere().radius()
            }
            avian3d::parry::shape::TypedShape::Polyline(polyline) => {
                polyline.local_bounding_sphere().radius()
            }
            avian3d::parry::shape::TypedShape::HalfSpace(_half_space) => f32::INFINITY,
            avian3d::parry::shape::TypedShape::HeightField(height_field) => {
                height_field.local_bounding_sphere().radius()
            }
            avian3d::parry::shape::TypedShape::Compound(compound) => {
                compound.local_bounding_sphere().radius()
            }
            avian3d::parry::shape::TypedShape::ConvexPolyhedron(convex_polyhedron) => {
                convex_polyhedron.local_bounding_sphere().radius()
            }
            avian3d::parry::shape::TypedShape::Cylinder(cylinder) => cylinder.radius,
            avian3d::parry::shape::TypedShape::Cone(cone) => cone.radius,
            avian3d::parry::shape::TypedShape::RoundCuboid(round_shape) => {
                round_shape.border_radius + round_shape.inner_shape.half_extents.max_element()
            }
            avian3d::parry::shape::TypedShape::RoundTriangle(round_shape) => {
                round_shape.border_radius + round_shape.inner_shape.circumcircle().1
            }
            avian3d::parry::shape::TypedShape::RoundCylinder(round_shape) => {
                round_shape.border_radius + round_shape.inner_shape.radius
            }
            avian3d::parry::shape::TypedShape::RoundCone(round_shape) => {
                round_shape.border_radius + round_shape.inner_shape.radius
            }
            avian3d::parry::shape::TypedShape::RoundConvexPolyhedron(round_shape) => {
                round_shape.border_radius + round_shape.inner_shape.local_bounding_sphere().radius()
            }
            avian3d::parry::shape::TypedShape::Custom(shape) => {
                shape.compute_local_bounding_sphere().radius()
            }
        }
    }
}

/// Properties computed during movement useful for gameplay systems.
///
/// Note this only includes results that are "transient" for a frame (or in other words, is
/// exclusively an output). For example, while "crouching" is technically a result of movement, it
/// is also used as input in the next frame.
#[derive(Component, Reflect, PartialEq, Debug, Default)]
pub struct CharacterControllerOutput {
    /// Details about an in progress mantle.
    ///
    /// This is [`None`] if a mantle is not in progress.
    pub mantle: Option<MantleOutput>,
    /// The entities this character is touching.
    pub touching_entities: Vec<TouchingEntity>,
}

/// Properties computing while mantling.
///
/// These are properties about the mantle that are transient and are not needed for future updates.
#[derive(Clone, Reflect, PartialEq, Debug)]
pub struct MantleOutput {
    /// The normal of the wall being mantled.
    pub wall_normal: Dir3,
    /// The position of the ledge on the wall.
    pub ledge_position: Vec3,
    /// The wall that is being mantled.
    pub wall_entity: Entity,
}

/// Data related to a hit during [`MoveAndSlide::move_and_slide`].
#[derive(Clone, Reflect, PartialEq, Debug)]
pub struct TouchingEntity {
    /// The entity of the collider that was hit by the shape.
    pub entity: Entity,

    /// The maximum distance that is safe to move in the given direction so that the collider
    /// still keeps a distance of `skin_width` to the other colliders.
    ///
    /// This is `0.0` when any of the following is true:
    ///
    /// - The collider started off intersecting another collider.
    /// - The collider is moving toward another collider that is already closer than `skin_width`.
    ///
    /// If you want to know the real distance to the next collision, use [`Self::collision_distance`].
    pub distance: f32,

    /// The hit point on the shape that was hit, expressed in world space.
    pub point: Vec3,

    /// The outward surface normal on the hit shape at `point`, expressed in world space.
    pub normal: Dir3,

    /// The position of the collider at the time of the move and slide iteration.
    pub character_position: Vec3,

    /// The velocity of the collider at the time of the move and slide iteration.
    pub character_velocity: Vec3,

    /// The raw distance to the next collision, not respecting skin width.
    /// To move the shape, use [`Self::distance`] instead.
    #[doc(alias = "time_of_impact")]
    pub collision_distance: f32,
}
impl From<MoveAndSlideHitData<'_>> for TouchingEntity {
    fn from(value: MoveAndSlideHitData<'_>) -> Self {
        Self {
            entity: value.entity,
            distance: value.distance,
            point: value.point,
            normal: *value.normal,
            character_position: *value.position,
            character_velocity: *value.velocity,
            collision_distance: value.collision_distance,
        }
    }
}
