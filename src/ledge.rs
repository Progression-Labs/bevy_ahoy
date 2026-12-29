//! The ledges a character takes, asked of a place: the controller asks where the character is, and
//! whoever foresees its flight asks where it will be ([`ledge_taken`]).

use avian3d::character_controller::move_and_slide::MoveHitData;
use bevy_time::Stopwatch;
use core::time::Duration;

use crate::{
    CharacterControllerDerivedProps, CharacterControllerState, HeldLedge, MantleOutput,
    MantleState, input::AccumulatedInput, prelude::*,
};

/// How far over a ledge the room to land on it is looked for (m).
pub(crate) const LANDING_CLEARANCE: f32 = 0.05;

/// How far a lip may stand out over the face under it (m) for a character close to that face to lean
/// out round it on its way up: a coping's, a sill's or a cornice's moulding. An eave is over that.
pub(crate) const LIP: f32 = 0.12;

/// The ledge a character in the air takes at `at`, moving at `velocity` and asked to move at
/// `wish_velocity`, `after` from now with its inputs held as they are: the controller's own rule, its
/// crane's before its mantle's.
#[allow(clippy::too_many_arguments)]
pub fn ledge_taken(
    move_and_slide: &EnvironmentMoveAndSlide,
    cfg: &CharacterController,
    derived: &CharacterControllerDerivedProps,
    state: &CharacterControllerState,
    input: &AccumulatedInput,
    (at, rotation): (Vec3, Quat),
    (velocity, wish_velocity): (Vec3, Vec3),
    after: Duration,
) -> Option<HeldLedge> {
    let probe = Probe {
        move_and_slide,
        cfg,
        derived,
        state,
        rotation,
    };
    let caught = catching(cfg, state, input);
    let asked = craned(cfg, input, after);
    // Both look for a wall the way it is asked to go: one look, as far as the farther of them, says
    // there is none.
    if let Ok(ahead) = Dir3::new(wish_velocity) {
        let reach = cfg.min_crane_ledge_space.max(cfg.max_ledge_grab_distance);
        probe.cast(derived.collider(state), at, ahead * reach)?;
    }
    // On the ground it takes none: a landing's last centimetres met the floor's own top as one.
    let lands = || {
        velocity.y <= cfg.unground_speed
            && probe
                .cast(
                    derived.collider(state),
                    at,
                    Vec3::NEG_Y * cfg.ground_distance,
                )
                .is_some_and(|hit| hit.normal1.y >= cfg.min_walk_cos)
    };
    if (asked || caught)
        && let Some(ledge) = probe.climbable(at, wish_velocity, velocity, cfg.crane_height)
        && (asked || within_jump(cfg, state, probe.over(at, &ledge)))
        && !lands()
    {
        return Some(ledge.held());
    }
    if (caught || mantled(cfg, input, after))
        && clear_of_last(cfg, state, after)
        && let Some(hold) = probe.holdable(at, wish_velocity)
        && !lands()
    {
        return Some(hold.ledge);
    }
    None
}

/// Whether a ledge met in the air is taken unasked: the character's own jump, the move into
/// the wall (the probes look along it), and an input that lets it. Hung from wherever the hands
/// reach it (the mantle's own reach); stood on only if the jump could have reached its top
/// ([`within_jump`]).
pub(crate) fn catching(
    cfg: &CharacterController,
    state: &CharacterControllerState,
    input: &AccumulatedInput,
) -> bool {
    cfg.catch_after_jump
        && input.parkour
        && state.jumped_from.is_some()
        && input.last_movement.is_some()
}

/// Whether the crane is asked for, `after` from now. An input given this very tick is held, and is
/// given again on every tick to come.
pub(crate) fn craned(cfg: &CharacterController, input: &AccumulatedInput, after: Duration) -> bool {
    lasts(&input.craned, after, cfg.crane_input_buffer)
}

/// Whether the mantle is asked for ([`craned`]).
pub(crate) fn mantled(
    cfg: &CharacterController,
    input: &AccumulatedInput,
    after: Duration,
) -> bool {
    lasts(&input.mantled, after, cfg.mantle_input_buffer)
}

fn lasts(asked: &Option<Stopwatch>, after: Duration, buffer: Duration) -> bool {
    asked.as_ref().is_some_and(|asked| {
        asked.elapsed().is_zero() || asked.elapsed().saturating_add(after) <= buffer
    })
}

/// A jump up off a ledge is on its way to the next: the one just left is not taken again.
pub(crate) fn clear_of_last(
    cfg: &CharacterController,
    state: &CharacterControllerState,
    after: Duration,
) -> bool {
    state.last_ledge_jump.elapsed().saturating_add(after) >= cfg.ledge_jump_regrab
}

/// Whether a ledge whose top is at `top` (m) is within the reach of the jump the character is in:
/// no higher over its take-off than the jump's own height. A ledge over that is climbed when the
/// climb is asked, never caught by a tap.
pub(crate) fn within_jump(
    cfg: &CharacterController,
    state: &CharacterControllerState,
    top: f32,
) -> bool {
    state
        .jumped_from
        .is_some_and(|from| top - from <= cfg.jump_height)
}

impl HeldLedge {
    /// The ledge whose top is at `top` over a wall with `point` on its face, before a character at
    /// `at`.
    pub(crate) fn of(at: Vec3, point: Vec3, wall_normal: Vec3, top: f32) -> Self {
        let wall = vec3(wall_normal.x, 0.0, wall_normal.z).normalize_or_zero();
        Self {
            edge: (at + wall * (point - at).dot(wall)).with_y(top),
            wall,
        }
    }
}

/// A ledge a climb can go over.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ledge {
    /// How far the body rises to go onto it from where it is (m), two skins over its top.
    pub height: f32,
    /// Its edge, at the height where the probe landing on it met it, and its wall.
    held: HeldLedge,
}

impl Ledge {
    pub fn held(&self) -> HeldLedge {
        self.held
    }
}

/// A ledge the hands can hang by, as the mantle that hangs by it starts.
pub(crate) struct Hold {
    pub ledge: HeldLedge,
    pub state: MantleState,
    pub output: MantleOutput,
}

/// What a character's probes for a ledge ask with.
pub(crate) struct Probe<'a, 'w, 's> {
    pub move_and_slide: &'a EnvironmentMoveAndSlide<'a, 'w, 's>,
    pub cfg: &'a CharacterController,
    pub derived: &'a CharacterControllerDerivedProps,
    pub state: &'a CharacterControllerState,
    pub rotation: Quat,
}

impl Probe<'_, '_, '_> {
    fn cast(&self, shape: &Collider, from: Vec3, movement: Vec3) -> Option<MoveHitData> {
        self.move_and_slide.cast_move(
            shape,
            from,
            self.rotation,
            movement,
            self.cfg.move_and_slide.skin_width,
            &self.cfg.filter,
        )
    }

    /// Where a character at `at`, close to a wall facing `wall_normal`, rises past what stops `shape`
    /// within `rise` (m) over it: [`LIP`] out from the wall, if there is room to go there and it rises
    /// further from there. None where nothing stops it, and under a ceiling or an eave.
    pub fn round_lip(
        &self,
        shape: &Collider,
        at: Vec3,
        wall_normal: Vec3,
        rise: f32,
    ) -> Option<Vec3> {
        let up = Vec3::Y * rise;
        let stopped = self.cast(shape, at, up)?.distance;
        let out = wall_normal * LIP;
        if self
            .cast(self.derived.collider(self.state), at, out)
            .is_some()
        {
            return None;
        }
        let further = self
            .cast(shape, at + out, up)
            .is_none_or(|hit| hit.distance > stopped + LANDING_CLEARANCE);
        further.then_some(at + out)
    }

    /// How high (m) the top of `ledge` is, met by a character at `at`.
    pub fn over(&self, at: Vec3, ledge: &Ledge) -> f32 {
        at.y + self.derived.pos_to_feet_dist(self.state) + ledge.height
            - 2.0 * self.cfg.move_and_slide.skin_width
    }

    /// A ledge at most `max_height` up that a character at `at`, moving at `velocity` and asked to
    /// move at `wish_velocity`, can climb onto.
    pub fn climbable(
        &self,
        at: Vec3,
        wish_velocity: Vec3,
        velocity: Vec3,
        max_height: f32,
    ) -> Option<Ledge> {
        let body = self.derived.collider(self.state);
        let min_depth = self.cfg.min_crane_ledge_space;
        let wish_dir = Dir3::new(wish_velocity)
            .or_else(|_| Dir3::new(velocity.with_y(0.0)))
            .ok()?;

        // Check wall
        let wall_hit = self.cast(body, at, wish_dir * min_depth)?;
        let wall_normal = vec3(wall_hit.normal1.x, 0.0, wall_hit.normal1.z).normalize_or_zero();
        if (-wall_normal).dot(*wish_dir) < self.cfg.min_crane_cos {
            return None;
        }

        // From under a lip, the climb goes up past it.
        let face = at;
        let (at, min_depth) = match self.round_lip(body, at, wall_normal, max_height) {
            Some(out) => (out, min_depth + LIP),
            None => (at, min_depth),
        };

        // step up
        let up_dist = self
            .cast(body, at, Vec3::Y * max_height)
            .map_or(max_height, |hit| hit.distance);

        // Move onto ledge (penetration explicitly allowed since the ledge can be below a wall)
        let over = at + Vec3::Y * up_dist - wall_normal * min_depth;

        // Move down
        let down_dist = self.cast(body, over, Vec3::NEG_Y * up_dist)?.distance;
        // The down cast stops a skin above the ledge. A body lifted exactly that far and cast
        // forward grazes the ledge's edge within its skin, so the landing reads as blocked: lift it
        // clear of the edge.
        let height = up_dist - down_dist + 2.0 * self.cfg.move_and_slide.skin_width;

        // Okay, we found a potentially ledge!

        // step up, and a little over: a body cast forward two skins above the ledge still grazes
        // its top somewhere along the cast about one time in two (a hit 0.17 m in, its normal the
        // ledge's own), and a body hanging still under the ledge then hangs there for good, since
        // nothing changes for the next try. The room to land is looked for clear of the surface.
        let lifted = height + LANDING_CLEARANCE;
        let above = at + Vec3::Y * lifted;

        // check the full climb

        // make sure we have enough space to land
        let onto = -wall_normal * min_depth;
        if self.cast(body, above, onto).is_some() {
            return None;
        }

        // If this doesn't hit, our climb was actually going through geometry. Bail.
        let hit = self.cast(body, above + onto, Vec3::NEG_Y * lifted)?;
        if hit.normal1.y < self.cfg.min_walk_cos {
            return None;
        }

        Some(Ledge {
            height,
            held: HeldLedge::of(face, wall_hit.point1, wall_normal, hit.point1.y),
        })
    }

    /// The ledge the hands of a character at `at`, asked to move at `wish_velocity`, can hang by.
    pub fn holdable(&self, at: Vec3, wish_velocity: Vec3) -> Option<Hold> {
        let hands = &self.derived.hand_collider;
        let body = self.derived.collider(self.state);
        let wish_dir = Dir3::new(wish_velocity)
            .or_else(|_| {
                let forward = self.state.orientation * Vec3::NEG_Z;
                Dir3::new(vec3(forward.x, 0.0, forward.z))
            })
            .ok()?;

        // Check wall
        let wall_hit = self.cast(body, at, wish_dir * self.cfg.max_ledge_grab_distance)?;
        let wall_normal = Dir3::new_unchecked(wall_hit.normal1);
        if (-wall_normal).dot(*wish_dir) < self.cfg.min_mantle_cos {
            return None;
        }

        let mut wall_pos = at + wish_dir * wall_hit.distance;
        wall_pos += self.move_and_slide.depenetrate(
            body,
            wall_pos,
            self.rotation,
            &((&self.cfg.move_and_slide).into()),
            &self.cfg.filter,
        );

        // From under a lip, the hands go up past it.
        let flat = vec3(wall_normal.x, 0.0, wall_normal.z).normalize_or_zero();
        let mut hand_to_wall_dist = self.derived.radius(self.state)
            + self.cfg.move_and_slide.skin_width
            + self.cfg.min_ledge_grab_space.half_size.z;
        if let Some(out) = self.round_lip(hands, wall_pos, flat, self.cfg.mantle_height) {
            wall_pos = out;
            hand_to_wall_dist += LIP;
        }

        // step up
        let up_dist = self
            .cast(hands, wall_pos, Vec3::Y * self.cfg.mantle_height)
            .map_or(self.cfg.mantle_height, |hit| hit.distance);

        // Move onto ledge (penetration explicitly allowed since the ledge can be below a wall)
        let onto = -wall_normal * hand_to_wall_dist;
        let over = wall_pos + Vec3::Y * up_dist + onto;

        // Move down
        let down_dist = self.cast(hands, over, Vec3::NEG_Y * up_dist)?.distance;
        let ledge_height = up_dist - down_dist;

        // Okay, we found a potential mantle!

        // step up, and a little over: hands cast forward at the very height the down cast stopped
        // at graze the ledge's top somewhere along the cast now and then, and the ledge reads as
        // having no room (a hang going along one found none every few steps).
        let lifted = ledge_height + LANDING_CLEARANCE;
        let above = wall_pos + Vec3::Y * lifted;

        // check the full mantle

        // make sure we have enough space to land
        if self.cast(hands, above, onto).is_some() {
            return None;
        }

        // If this doesn't hit, our mantle was actually going through geometry. Bail.
        let hit = self.cast(hands, above + onto, Vec3::NEG_Y * lifted)?;
        if hit.normal1.y < self.cfg.min_walk_cos {
            return None;
        }

        let height_left = ledge_height - self.derived.pos_to_head_dist(self.state)
            + self.cfg.climb_pull_up_height;
        if height_left < 0.0 {
            return None;
        }

        Some(Hold {
            ledge: HeldLedge::of(at, wall_hit.point1, *wall_normal, hit.point1.y),
            state: MantleState {
                height_left,
                top_over: hit.point1.y - (at.y + height_left),
                wall_normal,
            },
            output: MantleOutput {
                wall_normal,
                ledge_position: hit.point1,
                wall_entity: hit.entity,
            },
        })
    }
}
