from collections import OrderedDict
from enum import Enum
from functools import partial
from typing import List, Optional, Union
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jaxmarl.environments import MultiAgentEnv
from jaxmarl.environments import spaces
from typing import Tuple, Dict
import chex
from flax import struct
from flax.core.frozen_dict import FrozenDict
from jaxmarl.environments.overcooked_v2.common import (
    EXTENDED_ACTION_TO_DIRECTION,
    MAX_INGREDIENTS,
    TURN_ACTION_BASE,
    Actions,
    TurnActions,
    StaticObject,
    DynamicObject,
    Direction,
    Position,
    Agent,
)
from jaxmarl.environments.overcooked_v2.fov import (
    compute_fov_table,
    normalize_fov_distance,
)
from jaxmarl.environments.overcooked_v2.layouts import overcooked_v2_layouts, Layout
from jaxmarl.environments.overcooked_v2.memory import (
    MemoryType,
    age_feature,
    empty_frames,
    empty_last_seen,
    normalize_memory_horizon,
    past_frames_as_channels,
    push_frame,
    trace_age,
    update_last_seen,
)
from jaxmarl.environments.overcooked_v2.settings import (
    DELIVERY_REWARD,
    INDICATOR_ACTIVATION_COST,
    INDICATOR_ACTIVATION_TIME,
    POT_COOK_TIME,
    SHAPED_REWARDS,
)
from jaxmarl.environments.overcooked_v2.utils import (
    OvercookedPathPlanner,
    compute_view_box,
    get_closest_true_pos_no_directions,
    mark_adjacent_cells,
    tree_select,
    compute_enclosed_spaces,
)


class ObservationType(str, Enum):
    DEFAULT = "default"
    FEATURIZED = "featurized"


class FovType(str, Enum):
    # Forward cone that widens by one cell per side with every step of depth.
    CONE = "cone"


@chex.dataclass
class State:
    agents: Agent

    # width x height x 3
    # First channel: static items
    # Second channel: dynamic items (plates and ingredients)
    # Third channel: extra info
    grid: chex.Array

    time: chex.Array
    terminal: bool

    recipe: int

    new_correct_delivery: bool = False

    ingredient_permutations: Optional[chex.Array] = None

    # What each agent remembers of earlier observations, see memory.py. With last-seen
    # memory: "age" (num_agents, height, width), "others" and "dynamic" with a trailing
    # channel axis. With a frame stack: "frames" (num_agents, horizon + 1, height,
    # width, channels), newest first. None when the env has no memory.
    memory: Optional[Dict[str, chex.Array]] = None

    # Action each agent took in the step that led to this state, shape (num_agents,),
    # and -1 before the first step. None unless the env observes partner actions.
    last_actions: Optional[chex.Array] = None


class OvercookedV2(MultiAgentEnv):
    """Vanilla Overcooked"""

    def __init__(
        self,
        layout: Union[str, Layout] = "cramped_room",
        max_steps: int = 400,
        observation_type: Union[
            ObservationType, List[ObservationType]
        ] = ObservationType.DEFAULT,
        agent_view_size: Optional[int] = None,
        random_reset: bool = False,
        random_agent_positions: bool = False,
        start_cooking_interaction: bool = False,
        negative_rewards: bool = False,
        sample_recipe_on_delivery: bool = False,
        indicate_successful_delivery: bool = False,
        op_ingredient_permutations: List[int] = None,
        initial_state_buffer: Optional[State] = None,
        force_path_planning: bool = False,
        fix_obs_channels: bool = False,
        fov: Optional[Union[FovType, str]] = None,
        fov_distance: Optional[Union[int, float, str]] = None,
        turn_actions: bool = False,
        memory: Optional[Union[MemoryType, str]] = None,
        memory_horizon: Optional[Union[int, float, str]] = None,
        memory_countdown: bool = False,
        observe_partner_action: bool = False,
        constant_memory_channels: bool = False,
    ):
        """
        Initializes the OvercookedV2 environment.

        Args:
            layout (Layout): The layout configuration for the environment, defaulting to "cramped_room". Either a Layout object or a string key to look up a Layout in overcooked_v2_layouts.
            max_steps (int): The maximum number of steps in the environment.
            observation_type (Union[ObservationType, List[ObservationType]]): The type of observation to use. Can be a single ObservationType or a list of ObservationTypes, one for each agent.
            agent_view_size (Optional[int]): The number of blocks the agent can view in each direction, None for full grid.
            random_reset (bool): Whether to reset the environment with random agent positions, inventories and pot states.
            random_agent_positions (bool): Whether to randomize agent positions. Agents will not be moved outside of their room if they are placed in an enclosed space.
            start_cooking_interaction (bool): If false the pot starts cooking automatically once three ingredients are added, if true the pot starts cooking only after the agent interacts with it.
            negative_rewards (bool): Whether to use negative rewards.
            sample_recipe_on_delivery (bool): Whether to sample a new recipe when a delivery is made. Default is on reset only.
            indicate_successful_delivery (bool): Whether to indicate a delivery was successful in the observation.
            op_ingredient_permutations (list): List of ingredient indices to permute in the observation (Fixed per agent in one episode).
            initial_state_buffer (State): Initial state buffer to be used to reset the environment. On each reset, a state from this buffer will be used.
            force_path_planning (bool): Whether to force path planning in the environment. Used to access featurized obs manually.
            fix_obs_channels (bool): Whether the default observation declares every channel it produces. If false, the original channel count is kept, which drops the last channels on layouts with more than one ingredient.
            fov (Optional[FovType]): Heading-dependent field of view, None for the behavior selected by agent_view_size. With "cone" an agent sees its own cell and a forward cone whose rows are 3, 5, 7, ... cells wide, cut off behind opaque walls. The observation keeps the full grid, zeroes the cells out of sight and appends a visibility channel.
            fov_distance (Optional[int]): Forward depth of the field of view in cells. None, inf or "inf" lets it reach the end of the grid.
            turn_actions (bool): Whether to append the four TurnActions, which change the heading without moving, to the action space.
            memory (Optional[MemoryType]): Memory of earlier observations for an env with a fov, None for an observation of the current step only. Both memories show the fixed layout in full from the first step, so only what changes during an episode has to be seen. With "last_seen" the observation holds what the agent saw most recently in every cell, plus channels for the cells in sight, the cells it knows and the age of that knowledge. With "frame_stack" it holds the agent's observations of the last memory_horizon steps.
            memory_horizon (Optional[int]): Number of steps that information stays available. None, inf or "inf" never forgets and is only possible for "last_seen", 0 keeps nothing beyond the current step.
            observe_partner_action (bool): Whether an agent that sees another agent also sees the action it took in the previous step, as one channel per action at that agent's cell. Needs a fov. A memory keeps the action together with the rest of what was seen of that agent.
            constant_memory_channels (bool): Whether the full view appends the three channels that "last_seen" memory adds, with the constant values of an agent that sees every cell: in sight 1, known 1 and age 0. The observation then has the channels of the "last_seen" observation in the same order and as float32, so that a full-view baseline differs from it in content only. Needs fix_obs_channels and neither a fov nor agent_view_size.
            memory_countdown (bool): Whether a remembered pot timer keeps running down while the pot is out of sight and marks the pot as cooked when it reaches zero, as the real timer does. Needs "last_seen" memory.
        """

        if isinstance(layout, str):
            if layout not in overcooked_v2_layouts:
                raise ValueError(
                    f"Invalid layout: {layout}, allowed layouts: {overcooked_v2_layouts.keys()}"
                )
            layout = overcooked_v2_layouts[layout]
        elif not isinstance(layout, Layout):
            raise ValueError("Invalid layout, must be a Layout object or a string key")

        num_agents = len(layout.agent_positions)

        super().__init__(num_agents=num_agents)

        self.height = layout.height
        self.width = layout.width

        self.layout = layout

        self.initial_state_buffer = initial_state_buffer

        self.agents = [f"agent_{i}" for i in range(num_agents)]
        self.turn_actions = turn_actions
        self.action_set = jnp.array(
            list(Actions) + (list(TurnActions) if turn_actions else [])
        )

        if isinstance(observation_type, list):
            if len(observation_type) != num_agents:
                raise ValueError(
                    "Number of observation types must match the number of agents"
                )

        self.observation_type = observation_type

        self.agent_view_size = agent_view_size
        self.indicate_successful_delivery = indicate_successful_delivery
        self.fix_obs_channels = fix_obs_channels

        # Opaque walls get their own observation channel, which is added only for
        # layouts that contain one so that every other layout keeps its observation.
        self.has_opaque_wall = bool(
            np.any(layout.static_objects == StaticObject.OPAQUE_WALL)
        )
        obs_types = (
            observation_type
            if isinstance(observation_type, list)
            else [observation_type]
        )
        uses_default_obs = ObservationType.DEFAULT in obs_types

        self.fov = None if fov is None else FovType(fov)
        self.fov_distance = None
        self.fov_table = None
        if self.fov is None:
            if fov_distance is not None:
                raise ValueError("fov_distance needs a fov, such as fov='cone'")
        else:
            if agent_view_size is not None:
                raise ValueError("fov and agent_view_size cannot be combined")
            if any(obs_type != ObservationType.DEFAULT for obs_type in obs_types):
                raise ValueError("fov needs the default observation type for all agents")
            self.fov_distance = normalize_fov_distance(
                fov_distance, layout.height, layout.width
            )
            # Shape (height, width, 4, height, width): source y, source x, direction,
            # target y, target x.
            self.fov_table = jnp.asarray(
                compute_fov_table(layout.static_objects, self.fov_distance)
            )

        self.memory = None if memory is None else MemoryType(memory)
        self.memory_horizon = None
        if self.memory is None:
            if memory_horizon is not None:
                raise ValueError(
                    "memory_horizon needs a memory, such as memory='last_seen'"
                )
        else:
            if self.fov is None:
                raise ValueError("memory needs a fov, such as fov='cone'")
            self.memory_horizon = normalize_memory_horizon(memory_horizon)
            if self.memory == MemoryType.FRAME_STACK and self.memory_horizon is None:
                raise ValueError("A frame stack needs a finite memory_horizon")
            if self.memory == MemoryType.LAST_SEEN and num_agents > 2:
                # The observation sums the other agents into one set of layers, which
                # cannot keep one remembered trace per agent.
                raise ValueError("last_seen memory supports at most two agents")

        self.observe_partner_action = observe_partner_action
        if observe_partner_action and self.fov is None:
            raise ValueError("observe_partner_action needs a fov, such as fov='cone'")

        self.memory_countdown = memory_countdown
        if memory_countdown and self.memory != MemoryType.LAST_SEEN:
            raise ValueError("memory_countdown needs memory='last_seen'")

        self.constant_memory_channels = constant_memory_channels
        if constant_memory_channels:
            if self.fov is not None or agent_view_size is not None:
                raise ValueError(
                    "constant_memory_channels is for the full view, without a fov or "
                    "agent_view_size"
                )
            if not fix_obs_channels:
                raise ValueError("constant_memory_channels needs fix_obs_channels=True")
            if any(obs_type != ObservationType.DEFAULT for obs_type in obs_types):
                raise ValueError(
                    "constant_memory_channels needs the default observation type for all agents"
                )

        # The fov observation always declares its real channel count.
        if (
            self.has_opaque_wall
            and uses_default_obs
            and not (fix_obs_channels or self.fov is not None)
        ):
            raise ValueError(
                "A layout with opaque walls needs fix_obs_channels=True or a fov, because "
                "the original channel count would cut off the added wall channel"
            )

        self.obs_shape = self._get_obs_shape()

        self.max_steps = max_steps

        self.possible_recipes = jnp.array(layout.possible_recipes, dtype=jnp.int32)

        self.random_reset = random_reset
        self.random_agent_positions = random_agent_positions

        self.start_cooking_interaction = jnp.array(
            start_cooking_interaction, dtype=jnp.bool_
        )
        self.negative_rewards = negative_rewards
        self.sample_recipe_on_delivery = jnp.array(
            sample_recipe_on_delivery, dtype=jnp.bool_
        )

        self.enclosed_spaces = compute_enclosed_spaces(
            layout.static_objects == StaticObject.EMPTY,
        )

        self.op_ingredient_permutations = op_ingredient_permutations

        if (
            force_path_planning
            or observation_type == ObservationType.FEATURIZED
            or (
                isinstance(observation_type, list)
                and ObservationType.FEATURIZED in observation_type
            )
        ):
            move_area = layout.static_objects == StaticObject.EMPTY
            self.path_planer = OvercookedPathPlanner(move_area)

    def step_env(
        self,
        key: chex.PRNGKey,
        state: State,
        actions: Dict[str, chex.Array],
    ) -> Tuple[Dict[str, chex.Array], State, Dict[str, float], Dict[str, bool], Dict]:
        """Perform single timestep state transition."""

        acts = self.action_set.take(
            indices=jnp.array([actions[f"agent_{i}"] for i in range(self.num_agents)])
        )

        state, reward, shaped_rewards, deliveries = self.step_agents(key, state, acts)

        state = state.replace(time=state.time + 1)
        if self.observe_partner_action:
            state = state.replace(last_actions=acts.astype(jnp.int32))

        done = self.is_terminal(state)
        state = state.replace(terminal=done)
        state = self.update_memory(state)

        obs = self.get_obs(state)

        rewards = {f"agent_{i}": reward for i in range(self.num_agents)}
        shaped_rewards = {
            f"agent_{i}": shaped_reward
            for i, shaped_reward in enumerate(shaped_rewards)
        }

        dones = {f"agent_{i}": done for i in range(self.num_agents)}
        dones["__all__"] = done

        return (
            lax.stop_gradient(obs),
            lax.stop_gradient(state),
            rewards,
            dones,
            {
                "shaped_reward": shaped_rewards,
                # Deliveries each agent made in this step, shape (num_agents,). The
                # reward alone cannot tell them apart, since a correct and a wrong
                # delivery in one step cancel out.
                "correct_delivery": deliveries["correct"],
                "incorrect_delivery": deliveries["incorrect"],
            },
        )

    @partial(jax.jit, static_argnums=(0,))
    def _sample_op_ingredient_permutations(self, key: chex.PRNGKey) -> chex.Array:
        perm_indices = jnp.array(self.op_ingredient_permutations)

        def _ingredient_permutation(key):
            full_perm = jnp.arange(self.layout.num_ingredients)
            perm = jax.random.permutation(key, perm_indices)
            full_perm = full_perm.at[perm_indices].set(full_perm[perm])
            return full_perm

        key, subkey = jax.random.split(key)
        ing_keys = jax.random.split(subkey, self.num_agents)
        ingredient_permutations = jax.vmap(_ingredient_permutation)(ing_keys)

        return ingredient_permutations

    def reset(
        self,
        key: chex.PRNGKey,
    ) -> Tuple[Dict[str, chex.Array], State]:
        if self.initial_state_buffer is not None:
            num_states = jax.tree_util.tree_flatten(self.initial_state_buffer)[0][
                0
            ].shape[0]
            # jax.debug.print("num_states: {i}", i=num_states)
            print("num_states in buffer: ", num_states)
            sampled_state_idx = jax.random.randint(key, (), 0, num_states)
            sampled_state = jax.tree_util.tree_map(
                lambda x: x[sampled_state_idx], self.initial_state_buffer
            )
            return self.reset_from_state(sampled_state, key)

        layout = self.layout

        static_objects = layout.static_objects
        grid = jnp.stack(
            [
                static_objects,
                jnp.zeros_like(static_objects),  # ingredient channel
                jnp.zeros_like(static_objects),  # extra info channel
            ],
            axis=-1,
            dtype=jnp.int32,
        )

        num_agents = self.num_agents
        x_positions, y_positions = map(jnp.array, zip(*layout.agent_positions))
        agents = Agent(
            pos=Position(x=x_positions, y=y_positions),
            dir=jnp.full((num_agents,), Direction.UP),
            inventory=jnp.zeros((num_agents,), dtype=jnp.int32),
        )

        key, subkey = jax.random.split(key)
        recipe = self._sample_recipe(subkey)

        ingredient_permutations = None
        if self.op_ingredient_permutations:
            ingredient_permutations = self._sample_op_ingredient_permutations(key)

        state = State(
            agents=agents,
            grid=grid,
            time=0,
            terminal=False,
            recipe=recipe,
            new_correct_delivery=False,
            ingredient_permutations=ingredient_permutations,
        )

        key, key_randomize = jax.random.split(key)
        if self.random_reset:
            state = self._randomize_state(state, key_randomize)
        elif self.random_agent_positions:
            state = self._randomize_agent_positions(state, key_randomize)

        state = self._clear_last_actions(state)
        state = self.init_memory(state)
        obs = self.get_obs(state)

        return lax.stop_gradient(obs), lax.stop_gradient(state)

    def _clear_last_actions(self, state: State) -> State:
        """Mark that no agent has acted yet in this episode."""
        if not self.observe_partner_action:
            return state

        return state.replace(
            last_actions=jnp.full((self.num_agents,), -1, dtype=jnp.int32)
        )

    @partial(jax.jit, static_argnums=(0,))
    def reset_from_state(
        self,
        state: State,
        key: chex.PRNGKey,
    ) -> Tuple[Dict[str, chex.Array], State]:
        """
        Reset the environment from a given state. Grid and agents are copied from the state, other parameters are reset.
        """

        print("reset_from_state")

        ingredient_permutations = None
        if self.op_ingredient_permutations:
            ingredient_permutations = self._sample_op_ingredient_permutations(key)

        state = state.replace(
            time=0,
            terminal=False,
            new_correct_delivery=False,
            ingredient_permutations=ingredient_permutations,
        )

        # The given state may come from an env without memory or from mid-episode.
        state = self._clear_last_actions(state)
        state = self.init_memory(state)
        obs = self.get_obs(state)

        return lax.stop_gradient(obs), lax.stop_gradient(state)

    def _sample_recipe(self, key: chex.PRNGKey) -> int:
        fixed_recipe_idx = jax.random.randint(
            key, (), 0, self.possible_recipes.shape[0]
        )

        fixed_recipe = self.possible_recipes[fixed_recipe_idx]

        return DynamicObject.get_recipe_encoding(fixed_recipe)

    def _randomize_agent_positions(self, state: State, key: chex.PRNGKey) -> State:
        """Randomize agent positions."""
        num_agents = self.num_agents
        agents = state.agents

        def _select_agent_position(taken_mask, x):
            pos, key = x

            allowed_positions = (
                self.enclosed_spaces == self.enclosed_spaces[pos.y, pos.x]
            ) & ~taken_mask
            allowed_positions = allowed_positions.flatten()

            p = allowed_positions / jnp.sum(allowed_positions)
            agent_pos_idx = jax.random.choice(key, allowed_positions.size, (), p=p)
            agent_position = Position(
                x=agent_pos_idx % self.width, y=agent_pos_idx // self.width
            )

            new_taken_mask = taken_mask.at[agent_position.y, agent_position.x].set(True)
            return new_taken_mask, agent_position

        taken_mask = jnp.zeros_like(self.enclosed_spaces, dtype=jnp.bool_)
        key, subkey = jax.random.split(key)
        keys = jax.random.split(subkey, num_agents)
        _, agent_positions = jax.lax.scan(
            _select_agent_position, taken_mask, (agents.pos, keys)
        )

        # print("agent_positions: ", agent_positions)

        key, subkey = jax.random.split(key)
        directions = jax.random.randint(subkey, (num_agents,), 0, len(Direction))

        return state.replace(agents=agents.replace(pos=agent_positions, dir=directions))

    def _randomize_state(self, state: State, key: chex.PRNGKey) -> State:
        """Randomize the state of the environment."""

        key, subkey = jax.random.split(key)
        state = self._randomize_agent_positions(state, subkey)

        num_agents = self.num_agents
        agents = state.agents
        grid = state.grid

        # Agent inventory
        def _sample_inventory(key):
            key_dish, key_ing, key_inv = jax.random.split(key, 3)

            def _sample_dish(key):
                recipe_idx = jax.random.randint(key, (), 0, len(self.possible_recipes))
                recipe = self.possible_recipes[recipe_idx]
                return (
                    DynamicObject.get_recipe_encoding(recipe)
                    | DynamicObject.COOKED
                    | DynamicObject.PLATE
                )

            ingridient_idx = jax.random.randint(
                key_ing, (), 0, self.layout.num_ingredients
            )

            possible_inventory = jnp.array(
                [
                    DynamicObject.EMPTY,
                    DynamicObject.PLATE,
                    DynamicObject.ingredient(ingridient_idx),
                    _sample_dish(key_dish),
                ],
                dtype=jnp.int32,
            )

            inventory = jax.random.choice(
                key_inv, possible_inventory, (), p=jnp.array([0.5, 0.1, 0.25, 0.15])
            )
            return inventory

        key, subkey = jax.random.split(key)
        agent_inventories = jax.vmap(_sample_inventory)(
            jax.random.split(subkey, num_agents)
        )

        def _sample_grid_states_wrapper(cell, key):

            def _sample_pot_states(key):
                key, key_ing, key_num, key_timer = jax.random.split(key, 4)
                raw_ingridients = jax.random.randint(
                    key_ing, (3,), 0, self.layout.num_ingredients
                )
                raw_ingridients = jax.vmap(DynamicObject.ingredient)(raw_ingridients)

                partial_recipe = jax.random.randint(key_num, (), 1, 4)
                mask = jnp.arange(3) < partial_recipe

                pot_ingridients_masked = jnp.sum(raw_ingridients * mask)
                if self.start_cooking_interaction:
                    pot_ingridients_full = pot_ingridients_masked
                else:
                    # without an interaction the pot is always full when cooking
                    pot_ingridients_full = jnp.sum(raw_ingridients)

                pot_timer = jax.random.randint(key_timer, (), 0, POT_COOK_TIME) + 1

                possible_states = jnp.array(
                    [
                        cell,
                        [cell[0], pot_ingridients_masked, 0],
                        [cell[0], pot_ingridients_full, pot_timer],
                        [cell[0], pot_ingridients_full | DynamicObject.COOKED, 0],
                    ]
                )
                # 0 for do nothing, 1 for not started, 2 for started cooking, 3 for finished cooking
                return jax.random.choice(
                    key, possible_states, p=jnp.array([0.4, 0.35, 0.15, 0.1])
                )

            def _sample_counter_state(key):
                key, key_ing, key_dish = jax.random.split(key, 3)

                ingridient_idx = jax.random.randint(
                    key_ing, (), 0, self.layout.num_ingredients
                )
                dish_idx = jax.random.randint(
                    key_dish, (), 0, len(self.possible_recipes)
                )
                dish = (
                    DynamicObject.get_recipe_encoding(self.possible_recipes[dish_idx])
                    | DynamicObject.COOKED
                    | DynamicObject.PLATE
                )

                possible_states = jnp.array(
                    [
                        DynamicObject.EMPTY,
                        DynamicObject.PLATE,
                        DynamicObject.ingredient(ingridient_idx),
                        dish,
                    ]
                )

                ing_layer = jax.random.choice(
                    key, possible_states, p=jnp.array([0.5, 0.1, 0.3, 0.1])
                )
                return cell.at[1].set(ing_layer)

            is_pot = cell[0] == StaticObject.POT
            is_wall = cell[0] == StaticObject.WALL
            branch_idx = 1 * is_pot + 2 * is_wall

            return jax.lax.switch(
                branch_idx,
                [
                    lambda _: cell,
                    lambda key: _sample_pot_states(key),
                    lambda key: _sample_counter_state(key),
                ],
                key,
            )

        key, subkey = jax.random.split(key)
        key_grid = jax.random.split(subkey, (self.height, self.width))
        new_grid = jax.vmap(jax.vmap(_sample_grid_states_wrapper))(grid, key_grid)

        # print("new_grid: ", new_grid)

        return state.replace(
            agents=agents.replace(inventory=agent_inventories),
            grid=new_grid,
        )

    def _num_default_obs_layers(self) -> int:
        """Number of channels that get_obs_default produces."""
        num_ingredients = self.layout.num_ingredients

        # Position, one-hot direction and inventory (plate, cooked, one count per ingredient),
        # once for the observing agent and once for the sum of the other agents.
        agent_layers = 2 * (1 + 4 + 2 + num_ingredients)
        # Six fixed object types, the opaque wall on layouts that have one, and one
        # ingredient pile per ingredient.
        static_layers = 6 + int(self.has_opaque_wall) + num_ingredients
        # Items lying on the grid and the recipe, each encoded like an inventory.
        item_layers = 2 * (2 + num_ingredients)
        # Pot timer and the optional delivery indicator.
        extra_layers = 1 + int(self.indicate_successful_delivery)

        return agent_layers + static_layers + item_layers + extra_layers

    def _obs_block_sizes(self) -> Tuple[int, int, int, int]:
        """Channel counts of the four blocks of the base observation: the observer's
        own layers, the other agents' layers, the fixed layout, and everything else
        that changes during an episode."""
        num_ingredients = self.layout.num_ingredients

        own_layers = 1 + 4 + 2 + num_ingredients
        # The other agents have the same layers, plus their last action if observed.
        others_layers = own_layers + (
            len(self.action_set) if self.observe_partner_action else 0
        )
        static_layers = 6 + int(self.has_opaque_wall) + num_ingredients
        dynamic_layers = self._num_default_obs_layers() - 2 * own_layers - static_layers

        return own_layers, others_layers, static_layers, dynamic_layers

    def _num_base_obs_layers(self) -> int:
        """Number of channels of the base observation, see _base_obs."""
        return sum(self._obs_block_sizes())

    def _base_obs(
        self, state: State, default_obs: Optional[chex.Array] = None
    ) -> chex.Array:
        """The unmasked observation that a fov and a memory work on: the default
        observation of the full grid, with the other agents' last actions added to
        their layers if the env observes them. Shape (num_agents, height, width, C).

        Pass the default observation if it has been computed already."""
        all_obs = self.get_obs_default(state) if default_obs is None else default_obs
        if not self.observe_partner_action:
            return all_obs

        num_actions = len(self.action_set)
        agents = state.agents
        # One layer per action at each agent's own cell, all zero before its first step.
        own_action = jax.nn.one_hot(state.last_actions, num_actions, dtype=all_obs.dtype)
        per_agent = (
            jnp.zeros(
                (self.num_agents, self.height, self.width, num_actions),
                dtype=all_obs.dtype,
            )
            .at[jnp.arange(self.num_agents), agents.pos.y, agents.pos.x]
            .set(own_action)
        )
        # Each observer gets the actions of everyone but itself.
        other_actions = jnp.sum(per_agent, axis=0) - per_agent

        split = 2 * self._obs_block_sizes()[0]
        return jnp.concatenate(
            [all_obs[..., :split], other_actions, all_obs[..., split:]], axis=-1
        )

    def _split_obs_blocks(self, base_obs: chex.Array) -> Tuple[chex.Array, ...]:
        """Split the base observation along its channels into the observer's own
        layers, the other agents' layers, the fixed layout and the dynamic rest."""
        own_layers, others_layers, static_layers, _ = self._obs_block_sizes()
        bounds = [
            own_layers,
            own_layers + others_layers,
            own_layers + others_layers + static_layers,
        ]

        return tuple(jnp.split(base_obs, bounds, axis=-1))

    def _get_obs_shape(self) -> Tuple[int]:
        if self.agent_view_size:
            view_size = self.agent_view_size * 2 + 1
            view_width = min(self.width, view_size)
            view_height = min(self.height, view_size)
        else:
            view_width = self.width
            view_height = self.height

        def _get_obs_shape_single(obs_type):
            match obs_type:
                case ObservationType.DEFAULT:
                    if self.memory == MemoryType.LAST_SEEN:
                        # Channels for the cells in sight, the known cells and the age.
                        num_layers = self._num_base_obs_layers() + 3
                    elif self.memory == MemoryType.FRAME_STACK:
                        # The current frame in full, then per earlier step the other
                        # agents, the dynamic layers and the cells that were in sight.
                        _, others_layers, _, dynamic_layers = self._obs_block_sizes()
                        num_layers = (
                            self._num_base_obs_layers()
                            + 1
                            + self.memory_horizon * (others_layers + dynamic_layers + 1)
                        )
                    elif self.fov is not None:
                        # One more channel marks the cells in sight.
                        num_layers = self._num_base_obs_layers() + 1
                    elif self.constant_memory_channels:
                        # The in-sight, known and age channels of last-seen memory.
                        num_layers = self._num_default_obs_layers() + 3
                    elif self.fix_obs_channels:
                        num_layers = self._num_default_obs_layers()
                    else:
                        # Original formula, kept so that results obtained with it stay
                        # reproducible. It undercounts by num_ingredients - 1, so with
                        # agent_view_size the trailing channels (the pot timer among
                        # them) are sliced off, and without it the observation has more
                        # channels than the observation space declares.
                        num_ingredients = self.layout.num_ingredients
                        num_layers = 18 + 4 * (num_ingredients + 2)

                        if self.indicate_successful_delivery:
                            num_layers += 1

                    return (view_height, view_width, num_layers)
                case ObservationType.FEATURIZED:
                    num_pot_features = 10
                    base_features = 28

                    # TODO: maybe pass this as argument
                    num_pots = 2
                    total_features = self.num_agents * (
                        num_pots * num_pot_features + base_features
                    )
                    return (total_features,)
                case _:
                    raise ValueError(
                        f"Invalid observation type: {self.observation_type}"
                    )

        if isinstance(self.observation_type, list):
            return [
                _get_obs_shape_single(obs_type) for obs_type in self.observation_type
            ]

        return _get_obs_shape_single(self.observation_type)

    def get_obs(self, state: State) -> chex.Array:
        if not isinstance(self.observation_type, list):
            return self.get_obs_for_type(state, self.observation_type)

        all_obs = {}
        for i, obs_type in enumerate(self.observation_type):
            obs = self.get_obs_for_type(state, obs_type)
            key = f"agent_{i}"
            all_obs[key] = obs[key]
        return all_obs

    def get_obs_for_type(
        self, state: State, obs_type: ObservationType
    ) -> Dict[str, chex.Array]:
        match obs_type:
            case ObservationType.DEFAULT:
                all_obs = self.get_obs_default(state)
            case ObservationType.FEATURIZED:
                all_obs = self.get_obs_featurized(state)
            case _:
                raise ValueError(f"Invalid observation type: {self.observation_type}")

        def _mask_obs(obs, agent):
            view_size = self.agent_view_size
            pos = agent.pos

            padded_obs = jnp.pad(
                obs,
                ((view_size, view_size), (view_size, view_size), (0, 0)),
                mode="constant",
                constant_values=0,
            )

            sliced_obs = jax.lax.dynamic_slice(
                padded_obs,
                (pos.y, pos.x, 0),
                self.obs_shape,
            )

            return sliced_obs

        if self.agent_view_size is not None:
            all_obs = jax.vmap(_mask_obs)(all_obs, state.agents)

        if self.fov is not None:
            all_obs = self._base_obs(state, all_obs)

        if self.constant_memory_channels:
            # What last-seen memory reports to an agent that sees every cell: all in
            # sight, all known and nothing aged. Same channel order and dtype as there.
            all_obs = all_obs.astype(jnp.float32)
            ones = jnp.ones((*all_obs.shape[:-1], 2), dtype=jnp.float32)
            zeros = jnp.zeros((*all_obs.shape[:-1], 1), dtype=jnp.float32)
            all_obs = jnp.concatenate([all_obs, ones, zeros], axis=-1)

        if self.memory is not None:
            all_obs = self._get_memory_obs(state, all_obs)
        elif self.fov is not None:
            # Keep the full grid in absolute coordinates, blank every channel of the
            # cells out of sight and say which cells are in sight, so that an unseen
            # cell cannot be mistaken for empty floor.
            visible = self.get_fov_mask(state)[..., None]
            all_obs = jnp.where(visible, all_obs, 0)
            all_obs = jnp.concatenate(
                [all_obs, visible.astype(all_obs.dtype)], axis=-1
            )

        return {f"agent_{i}": obs for i, obs in enumerate(all_obs)}

    def get_fov_mask(self, state: State) -> chex.Array:
        """Cells each agent sees, as a boolean array of shape (num_agents, height, width)."""
        if self.fov_table is None:
            raise ValueError("The environment was created without a fov")

        agents = state.agents
        return self.fov_table[agents.pos.y, agents.pos.x, agents.dir]

    def _current_frame(self, state: State, all_obs: chex.Array) -> chex.Array:
        """What an agent takes in at this step beyond its own state and the fixed
        layout: the other agents and the dynamic layers where it sees them, and the
        cells in sight. Shape (num_agents, height, width, P)."""
        _, others, _, dynamic = self._split_obs_blocks(all_obs)
        visible = self.get_fov_mask(state)[..., None]

        return jnp.concatenate(
            [
                jnp.where(visible, others, 0),
                jnp.where(visible, dynamic, 0),
                visible.astype(all_obs.dtype),
            ],
            axis=-1,
        )

    def init_memory(self, state: State) -> State:
        """Start the agents' memory from what they see in the given state."""
        return self._advance_memory(state, start=True)

    def update_memory(self, state: State) -> State:
        """Take what the agents see in the given state into their memory. step_env
        calls this once per step, after the agents have moved."""
        return self._advance_memory(state, start=False)

    def _advance_memory(self, state: State, start: bool) -> State:
        if self.memory is None:
            return state

        all_obs = self._base_obs(state)

        if self.memory == MemoryType.LAST_SEEN:
            _, others, _, dynamic = self._split_obs_blocks(all_obs)
            visible = self.get_fov_mask(state)
            previous = (
                empty_last_seen(visible, others, dynamic) if start else state.memory
            )
            countdown = None
            if self.memory_countdown:
                # The dynamic layers start with the items on the grid (plate, cooked,
                # one count per ingredient) and the recipe in the same encoding, then
                # comes the pot timer. Cooking is deterministic: the timer drops by
                # one per step and the pot's content turns cooked when it hits zero.
                item_layers = 2 + self.layout.num_ingredients
                countdown = (2 * item_layers, 1)
            new_memory = update_last_seen(
                previous, visible, others, dynamic, self.memory_horizon, countdown
            )
        else:
            frame = self._current_frame(state, all_obs)
            previous = (
                empty_frames(frame, self.memory_horizon)
                if start
                else state.memory["frames"]
            )
            new_memory = {"frames": push_frame(previous, frame)}

        return state.replace(memory=new_memory)

    def _get_memory_obs(self, state: State, all_obs: chex.Array) -> chex.Array:
        """Observation of an env with memory, built from the base observation of the
        full grid and from state.memory.

        The observer's own layers and the fixed layout are always current. Last-seen
        memory fills the other agents' and the dynamic layers from memory and appends
        the cells in sight, the known cells and the age feature. A frame stack shows
        those layers for the current step and appends the earlier frames."""
        own, others, static, dynamic = self._split_obs_blocks(all_obs)
        visible = self.get_fov_mask(state)[..., None]

        if self.memory == MemoryType.LAST_SEEN:
            age = state.memory["age"]
            # With a finite horizon the oldest information has age_feature 1. Without
            # one, the episode length bounds the age.
            scale = (
                self.max_steps if self.memory_horizon is None else self.memory_horizon
            )
            parts = [
                own,
                state.memory["others"],
                static,
                state.memory["dynamic"],
                visible,
                (age >= 0)[..., None],
                age_feature(age, scale)[..., None],
            ]
            return jnp.concatenate(
                [part.astype(jnp.float32) for part in parts], axis=-1
            )

        return jnp.concatenate(
            [
                own,
                jnp.where(visible, others, 0),
                static,
                jnp.where(visible, dynamic, 0),
                visible.astype(all_obs.dtype),
                past_frames_as_channels(state.memory["frames"]),
            ],
            axis=-1,
        )

    def get_trace_age(self, state: State) -> chex.Array:
        """Steps since each agent last saw the other agent, shape (num_agents,): 0
        while it is in sight and -1 when no trace of it is remembered. Needs last-seen
        memory."""
        if self.memory != MemoryType.LAST_SEEN:
            raise ValueError("The environment was created without last_seen memory")

        return trace_age(state.memory)

    def get_obs_default(self, state: State) -> Dict[str, chex.Array]:

        width = self.width
        height = self.height
        num_ingredients = self.layout.num_ingredients

        static_objects = state.grid[:, :, 0]
        ingredients = state.grid[:, :, 1]
        extra_info = state.grid[:, :, 2]

        static_encoding = [
            StaticObject.WALL,
            StaticObject.GOAL,
            StaticObject.POT,
            StaticObject.RECIPE_INDICATOR,
            StaticObject.BUTTON_RECIPE_INDICATOR,
            StaticObject.PLATE_PILE,
        ]
        if self.has_opaque_wall:
            static_encoding.append(StaticObject.OPAQUE_WALL)
        static_encoding = jnp.array(static_encoding)
        static_layers = static_objects[..., None] == static_encoding
        # print("static_layers: ", static_layers.shape)

        def _ingridient_layers(ingredients, ingredient_mapping=None):
            shift = jnp.array([0, 1] + [2 * (i + 1) for i in range(num_ingredients)])
            mask = jnp.array([0x1, 0x1] + [0x3] * num_ingredients)

            layers = ingredients[..., None] >> shift
            layers = layers & mask

            if ingredient_mapping is not None:
                layers = layers.at[..., 2:].set(
                    layers[..., 2:][..., ingredient_mapping]
                )

            return layers

        # ingredients_layers = _ingridient_layers(ingredients)
        # print("ingredients_layers: ", ingredients_layers.shape)

        recipe_indicator_mask = static_objects == StaticObject.RECIPE_INDICATOR
        button_recipe_indicator_mask = (
            static_objects == StaticObject.BUTTON_RECIPE_INDICATOR
        ) & (extra_info > 0)

        recipe_ingridients = jnp.where(
            recipe_indicator_mask | button_recipe_indicator_mask, state.recipe, 0
        )
        # recipe_layers = _ingridient_layers(recipe_ingridients)
        # print("recipe_layers: ", recipe_layers.shape)

        extra_info = state.grid[:, :, 2]
        pot_timer_layer = jnp.where(static_objects == StaticObject.POT, extra_info, 0)
        new_correct_delivery_layer = jnp.where(
            static_objects == StaticObject.GOAL, state.new_correct_delivery, 0
        )

        extra_layers = [
            pot_timer_layer,
        ]

        if self.indicate_successful_delivery:
            extra_layers.append(new_correct_delivery_layer)

        extra_layers = jnp.stack(extra_layers, axis=-1)

        def _agent_layers(agent, ingredient_mapping=None):
            pos = agent.pos
            direction = agent.dir
            inv = agent.inventory

            pos_layers = (
                jnp.zeros((height, width, 1), dtype=jnp.uint8)
                .at[pos.y, pos.x, 0]
                .set(1)
            )
            dir_layers = (
                jnp.zeros((height, width, 4), dtype=jnp.uint8)
                .at[pos.y, pos.x, direction]
                .set(1)
            )
            inv_grid = jnp.zeros_like(ingredients).at[pos.y, pos.x].set(inv)
            inv_layers = _ingridient_layers(
                inv_grid, ingredient_mapping=ingredient_mapping
            )

            return jnp.concatenate(
                [
                    pos_layers,
                    dir_layers,
                    inv_layers,
                ],
                axis=-1,
            )



        def _agent_obs(agent_id):
            ingredient_mapping = None
            if self.op_ingredient_permutations:
                ingredient_mapping = state.ingredient_permutations[agent_id]

            agent_layers = jax.vmap(
                partial(_agent_layers, ingredient_mapping=ingredient_mapping)
            )(state.agents)
            agent_layer = agent_layers[agent_id]
            all_agent_layers = jnp.sum(agent_layers, axis=0)

            other_agent_layers = all_agent_layers - agent_layer
            # print("agent_layer: ", agent_layer.shape)

            ingredients_layers = _ingridient_layers(
                ingredients, ingredient_mapping=ingredient_mapping
            )
            # print("ingredients_layers: ", ingredients_layers.shape)

            recipe_layers = _ingridient_layers(
                recipe_ingridients, ingredient_mapping=ingredient_mapping
            )
            # print("recipe_layers: ", recipe_layers.shape)

            ingredient_pile_encoding = jnp.array(
                [StaticObject.INGREDIENT_PILE_BASE + i for i in range(num_ingredients)]
            )
            if self.op_ingredient_permutations:
                ingredient_pile_encoding = ingredient_pile_encoding[ingredient_mapping]

            ingredient_pile_layers = (
                static_objects[..., None] == ingredient_pile_encoding
            )

            return jnp.concatenate(
                [
                    agent_layer,
                    other_agent_layers,
                    static_layers,
                    ingredient_pile_layers,
                    ingredients_layers,
                    recipe_layers,
                    extra_layers,
                ],
                axis=-1,
            )

        return jax.vmap(_agent_obs)(jnp.arange(self.num_agents))

    def get_obs_featurized(self, state: State) -> chex.Array:
        """
        Observation to match featurized observation from OvercookedAI, this method is used to featurize the state of the environment.
        Encode state with some manually designed features. Works for arbitrary number of players

        Arguments:
            overcooked_state (OvercookedState): state we wish to featurize
            num_pots (int): Encode the state (ingredients, whether cooking or not, etc) of the 'num_pots' closest pots to each player.
                If i < num_pots pots are reachable by player i, then pots [i+1, num_pots] are encoded as all zeros. Changing this
                impacts the shape of the feature encoding

        Returns:
            ordered_features (list[np.Array]): The ith element contains a player-centric featurized view for the ith player

            The encoding for player i is as follows:

                [player_i_features, other_player_features player_i_dist_to_other_players, player_i_position]

                player_{i}_features (length num_pots*10 + 28):
                    pi_orientation: length 4 one-hot-encoding of direction currently facing
                    pi_obj: length 4 one-hot-encoding of object currently being held (all 0s if no object held)
                    pi_closest_{onion|tomato|dish|soup|serving|empty_counter}: (dx, dy) where dx = x dist to item, dy = y dist to item. (0, 0) if item is currently held
                    pi_cloest_soup_n_{onions|tomatoes}: int value for number of this ingredient in closest soup
                    pi_closest_pot_{j}_exists: {0, 1} depending on whether jth closest pot found. If 0, then all other pot features are 0. Note: can
                        be 0 even if there are more than j pots on layout, if the pot is not reachable by player i
                    pi_closest_pot_{j}_{is_empty|is_full|is_cooking|is_ready}: {0, 1} depending on boolean value for jth closest pot
                    pi_closest_pot_{j}_{num_onions|num_tomatoes}: int value for number of this ingredient in jth closest pot
                    pi_closest_pot_{j}_cook_time: int value for seconds remaining on soup. -1 if no soup is cooking
                    pi_closest_pot_{j}: (dx, dy) to jth closest pot from player i location
                    pi_wall: length 4 boolean value of whether player i has wall in each direction

                other_player_features (length (num_players - 1)*(num_pots*10 + 24)):
                    ordered concatenation of player_{j}_features for j != i

                player_i_dist_to_other_players (length (num_players - 1)*2):
                    [player_j.pos - player_i.pos for j != i]

                player_i_position (length 2)
        """
        if self.layout.num_ingredients > 1:
            # environment dynamics with two ingredients differs to the original OvercookedAI
            raise NotImplementedError(
                "Featurized observation not implemented for more than 1 ingredient"
            )

        # TODO: maybe pass as argument
        num_pots = 2
        ignore_counters = False

        onion = DynamicObject.ingredient(0)
        recipe = 3 * onion
        soup = recipe | DynamicObject.COOKED | DynamicObject.PLATE

        move_area = state.grid[:, :, 0] == StaticObject.EMPTY

        def _player_features(agent):
            pos = agent.pos
            direction = agent.dir
            inv = agent.inventory

            reachable_area = self.enclosed_spaces == self.enclosed_spaces[pos.y, pos.x]
            reachable_area = mark_adjacent_cells(reachable_area)

            # pi_orientation: [NORTH, SOUTH, EAST, WEST]
            dir_features = jax.nn.one_hot(direction, 4)

            # pi_obj: ["onion", "soup", "dish", "tomato"]
            items = jnp.array(
                [
                    DynamicObject.ingredient(0),
                    soup,
                    DynamicObject.PLATE,
                    DynamicObject.ingredient(1),
                ]
            )
            inv_features = inv[..., None] == items

            def _closest_features(
                static_locator=None,
                dynamic_locator=None,
                no_ingredients=False,
                not_in_pot=True,
            ):
                mask = jnp.zeros((self.height, self.width), dtype=jnp.bool_)
                if static_locator:
                    static_mask = state.grid[:, :, 0] == static_locator
                    if no_ingredients:
                        static_mask &= state.grid[:, :, 1] == DynamicObject.EMPTY
                    mask |= static_mask
                if dynamic_locator:
                    dynamic_mask = state.grid[:, :, 1] == dynamic_locator
                    if not_in_pot:
                        dynamic_mask &= state.grid[:, :, 0] != StaticObject.POT
                    if ignore_counters:
                        dynamic_mask &= state.grid[:, :, 0] != StaticObject.WALL
                    mask |= dynamic_mask
                    mask = mask.at[pos.y, pos.x].set(inv == dynamic_locator)

                mask &= reachable_area


                obj_pos, is_valid = self.path_planer.get_closest_target_pos(
                    mask, pos, direction
                )

                delta = obj_pos.delta(pos)
                return jax.lax.select(is_valid, delta, jnp.array([0, 0]))

            # pi_closest_{onion|tomato|dish|soup|serving|empty_counter}
            onion_features = _closest_features(
                static_locator=StaticObject.ingredient_pile(0),
                dynamic_locator=DynamicObject.ingredient(0),
            )
            tomato_features = _closest_features(
                static_locator=StaticObject.ingredient_pile(1),
                dynamic_locator=DynamicObject.ingredient(1),
            )
            dish_features = _closest_features(
                static_locator=StaticObject.PLATE_PILE,
                dynamic_locator=DynamicObject.PLATE,
            )
            soup_features = _closest_features(dynamic_locator=soup)
            serving_features = _closest_features(static_locator=StaticObject.GOAL)
            empty_counter_features = _closest_features(
                static_locator=StaticObject.WALL, no_ingredients=True
            )
            if ignore_counters:
                empty_counter_features = jnp.array([0, 0])

            # pi_closest_soup_n_{onions|tomatoes}
            # we assume that recipe is always 3 onions
            soup_on_grid_mask = state.grid[:, :, 1] == soup
            if ignore_counters:
                soup_on_grid_mask &= state.grid[:, :, 0] != StaticObject.WALL
            soup_onions = jax.lax.select(
                jnp.any(soup_on_grid_mask) | (inv == soup), 3, 0
            )
            soup_tomatoes = 0
            soup_ingredient_features = jnp.array([soup_onions, soup_tomatoes])

            def _compute_pot_features(agent, pot_pos, pot_ing, pot_timer):
                # pi_closest_pot_{j}_exists
                pot_exists = 1

                # pi_closest_pot_{j}_{is_empty|is_full|is_cooking|is_ready}
                pot_empty = pot_ing == DynamicObject.EMPTY
                pot_full = DynamicObject.ingredient_count(pot_ing) == 3
                pot_cooking = pot_timer > 0
                pot_ready = (pot_ing & DynamicObject.COOKED) == DynamicObject.COOKED

                # pi_closest_pot_{j}_{num_onions|num_tomatoes}
                num_onions = DynamicObject.ingredient_count(pot_ing)
                num_tomatoes = 0

                # pi_closest_pot_{j}_cook_time
                cook_time = pot_timer

                # pi_closest_pot_{j}
                pot_deltas = pot_pos.delta(agent.pos)

                pot_features = jnp.array(
                    [
                        pot_exists,
                        pot_empty,
                        pot_full,
                        pot_cooking,
                        pot_ready,
                        num_onions,
                        num_tomatoes,
                        cook_time,
                        *pot_deltas,
                    ]
                )
                return pot_features

            pot_mask = state.grid[:, :, 0] == StaticObject.POT
            pot_mask &= reachable_area

            all_pot_features = jnp.zeros((num_pots, 10))
            for i in range(num_pots):

                def _process_pot(pos):
                    y, x = pos.y, pos.x
                    pot_ing = state.grid[y, x, 1]
                    pot_timer = state.grid[y, x, 2]

                    return _compute_pot_features(agent, pos, pot_ing, pot_timer)

                pot_pos, is_valid = self.path_planer.get_closest_target_pos(
                    pot_mask, pos, direction
                )

                pot_features = jax.lax.cond(
                    is_valid,
                    _process_pot,
                    lambda _: jnp.zeros(10, dtype=jnp.int32),
                    pot_pos,
                )
                pot_mask = pot_mask.at[pot_pos.y, pot_pos.x].set(False)

                all_pot_features = all_pot_features.at[i].set(pot_features)

            all_pot_features = all_pot_features.flatten()

            # pi_wall: [NORTH, SOUTH, EAST, WEST]
            wall_mask = ~move_area
            wall_features = jnp.array(
                [
                    wall_mask[pos.y - 1, pos.x],
                    wall_mask[pos.y + 1, pos.x],
                    wall_mask[pos.y, pos.x + 1],
                    wall_mask[pos.y, pos.x - 1],
                ]
            )

            return jnp.concatenate(
                [
                    dir_features,
                    inv_features,
                    onion_features,
                    tomato_features,
                    dish_features,
                    soup_features,
                    soup_ingredient_features,
                    serving_features,
                    empty_counter_features,
                    all_pot_features,
                    wall_features,
                ]
            )

        all_player_features = jax.vmap(_player_features)(state.agents)

        def _agent_obs(agent, i):
            agent_features = all_player_features[i]

            other_agent_selector = jnp.arange(self.num_agents - 1)
            other_agent_selector += other_agent_selector >= i
            # print("other_agent_selector: ", other_agent_selector)

            other_player_features = jnp.concatenate(
                all_player_features[other_agent_selector], axis=-1
            )

            # print("agent_features: ", agent_features)
            # print("other_player_features: ", other_player_features)

            def _dist_to_other_players(other_agent):
                return other_agent.pos.delta(agent.pos)

            dist_to_other_players = jax.vmap(_dist_to_other_players)(state.agents)
            dist_to_other_players = dist_to_other_players[
                other_agent_selector
            ].flatten()

            # print("dist_to_other_players: ", dist_to_other_players)
            # print("agent_pos: ", agent.pos.to_array())

            return jnp.concatenate(
                [
                    agent_features,
                    other_player_features,
                    dist_to_other_players,
                    agent.pos.to_array(),
                ],
                axis=-1,
            )

        return jax.vmap(_agent_obs)(state.agents, jnp.arange(self.num_agents))

    def step_agents(
        self,
        key: chex.PRNGKey,
        state: State,
        actions: chex.Array,
    ) -> Tuple[State, float, chex.Array, Dict[str, chex.Array]]:
        grid = state.grid

        # print("actions: ", actions)

        # Move action:
        # 1. move agent to new position (if possible on the grid)
        # 2. resolve collisions
        # 3. prevent swapping
        def _move_wrapper(agent, action):
            direction = EXTENDED_ACTION_TO_DIRECTION[action]
            # A turn action only changes the heading.
            is_turn = action >= TURN_ACTION_BASE

            def _move(agent, dir):
                pos = agent.pos
                new_pos = pos.move_in_bounds(dir, self.width, self.height)

                new_pos = tree_select(
                    (grid[new_pos.y, new_pos.x, 0] == StaticObject.EMPTY) & ~is_turn,
                    new_pos,
                    pos,
                )

                return agent.replace(pos=new_pos, dir=direction)

            return jax.lax.cond(
                direction != -1,
                _move,
                lambda a, _: a,
                agent,
                direction,
            )

        new_agents = jax.vmap(_move_wrapper)(state.agents, actions)

        # Resolve collisions:
        def _masked_positions(mask):
            return tree_select(mask, state.agents.pos, new_agents.pos)

        def _get_collisions(mask):
            positions = _masked_positions(mask)

            collision_grid = jnp.zeros((self.height, self.width))
            collision_grid, _ = jax.lax.scan(
                lambda grid, pos: (grid.at[pos.y, pos.x].add(1), None),
                collision_grid,
                positions,
            )

            collision_mask = collision_grid > 1

            collisions = jax.vmap(lambda p: collision_mask[p.y, p.x])(positions)
            return collisions

        initial_mask = jnp.zeros((self.num_agents,), dtype=bool)
        mask = jax.lax.while_loop(
            lambda mask: jnp.any(_get_collisions(mask)),
            lambda mask: mask | _get_collisions(mask),
            initial_mask,
        )
        new_agents = new_agents.replace(pos=_masked_positions(mask))

        # Prevent swapping:
        def _compute_swapped_agents(original_positions, new_positions):
            original_positions = original_positions.to_array()
            new_positions = new_positions.to_array()

            original_pos_expanded = jnp.expand_dims(original_positions, axis=0)
            new_pos_expanded = jnp.expand_dims(new_positions, axis=1)

            swap_mask = (original_pos_expanded == new_pos_expanded).all(axis=-1)
            swap_mask = jnp.fill_diagonal(swap_mask, False, inplace=False)

            swap_pairs = jnp.logical_and(swap_mask, swap_mask.T)

            swapped_agents = jnp.any(swap_pairs, axis=0)
            return swapped_agents

        swap_mask = _compute_swapped_agents(state.agents.pos, new_agents.pos)
        new_agents = new_agents.replace(pos=_masked_positions(swap_mask))

        # Interact action:
        def _interact_wrapper(carry, x):
            agent, action = x
            is_interact = action == Actions.interact

            def _interact(carry, agent):
                grid, correct_delivery, reward = carry

                (
                    new_grid,
                    new_agent,
                    new_correct_delivery,
                    interact_reward,
                    shaped_reward,
                    delivery,
                ) = self.process_interact(
                    grid, agent, new_agents.inventory, state.recipe
                )

                carry = (
                    new_grid,
                    correct_delivery | new_correct_delivery,
                    reward + interact_reward,
                )
                events = (new_correct_delivery, delivery & ~new_correct_delivery)
                return carry, (new_agent, shaped_reward, events)

            return jax.lax.cond(
                is_interact,
                _interact,
                lambda c, a: (c, (a, 0.0, (False, False))),
                carry,
                agent,
            )

        carry = (grid, False, 0.0)
        xs = (new_agents, actions)
        (
            (new_grid, new_correct_delivery, reward),
            (new_agents, shaped_rewards, (correct_deliveries, incorrect_deliveries)),
        ) = jax.lax.scan(_interact_wrapper, carry, xs)

        # Update extra info:
        def _timestep_wrapper(cell):
            def _cook(cell):
                is_cooking = cell[2] > 0
                new_extra = jax.lax.select(is_cooking, cell[2] - 1, cell[2])
                finished_cooking = is_cooking * (new_extra == 0)
                new_ingredients = cell[1] | (finished_cooking * DynamicObject.COOKED)

                return jnp.array([cell[0], new_ingredients, new_extra])

            def _indicator(cell):
                new_extra = jnp.clip(cell[2] - 1, min=0)
                return cell.at[2].set(new_extra)

            # return jax.lax.cond(is_pot, _cook, lambda x: x, cell)

            branches = (
                jnp.array(
                    [
                        StaticObject.POT,
                        StaticObject.BUTTON_RECIPE_INDICATOR,
                    ]
                )
                == cell[0]
            )

            branch_idx = jax.lax.select(
                jnp.any(branches),
                jnp.argmax(branches) + 1,
                0,
            )

            return jax.lax.switch(
                branch_idx,
                [
                    lambda x: x,
                    _cook,
                    _indicator,
                ],
                cell,
            )

        new_grid = jax.vmap(jax.vmap(_timestep_wrapper))(new_grid)

        sample_new_recipe = new_correct_delivery & self.sample_recipe_on_delivery

        key, subkey = jax.random.split(key)
        new_recipe = jax.lax.cond(
            sample_new_recipe,
            lambda _, key: self._sample_recipe(key),
            lambda r, _: r,
            state.recipe,
            subkey,
        )

        return (
            state.replace(
                agents=new_agents,
                grid=new_grid,
                recipe=new_recipe,
                new_correct_delivery=new_correct_delivery,
            ),
            reward,
            shaped_rewards,
            {
                "correct": correct_deliveries.astype(jnp.float32),
                "incorrect": incorrect_deliveries.astype(jnp.float32),
            },
        )

    def process_interact(
        self,
        grid: chex.Array,
        agent: Agent,
        all_inventories: jnp.ndarray,
        recipe: int,
    ):
        """Assume agent took interact actions. Result depends on what agent is facing and what it is holding."""

        inventory = agent.inventory
        fwd_pos = agent.get_fwd_pos()

        shaped_reward = jnp.array(0, dtype=float)

        interact_cell = grid[fwd_pos.y, fwd_pos.x]

        interact_item = interact_cell[0]
        interact_ingredients = interact_cell[1]
        interact_extra = interact_cell[2]
        plated_recipe = recipe | DynamicObject.PLATE | DynamicObject.COOKED

        # Booleans depending on what the object is
        object_is_plate_pile = interact_item == StaticObject.PLATE_PILE
        object_is_ingredient_pile = StaticObject.is_ingredient_pile(interact_item)

        object_is_pile = object_is_plate_pile | object_is_ingredient_pile
        object_is_pot = interact_item == StaticObject.POT
        object_is_goal = interact_item == StaticObject.GOAL
        object_is_wall = interact_item == StaticObject.WALL
        onject_is_button_recipe_indicator = (
            interact_item == StaticObject.BUTTON_RECIPE_INDICATOR
        )

        object_has_no_ingredients = interact_ingredients == 0

        inventory_is_empty = inventory == 0
        inventory_is_ingredient = DynamicObject.is_ingredient(inventory)
        # print("inventory_is_ingredient: ", inventory_is_ingredient)
        inventory_is_plate = inventory == DynamicObject.PLATE
        inventory_is_dish = (inventory & DynamicObject.COOKED) != 0

        merged_ingredients = interact_ingredients + inventory
        # print("merged_ingredients: ", merged_ingredients)

        pot_is_cooking = object_is_pot * (interact_extra > 0)
        pot_is_cooked = object_is_pot * (
            interact_ingredients & DynamicObject.COOKED != 0
        )
        pot_is_idle = object_is_pot * ~pot_is_cooking * ~pot_is_cooked

        successful_dish_pickup = pot_is_cooked * inventory_is_plate
        is_dish_pickup_useful = merged_ingredients == plated_recipe
        shaped_reward += (
            successful_dish_pickup
            * is_dish_pickup_useful
            * SHAPED_REWARDS["DISH_PICKUP"]
        )

        successful_pickup = (
            object_is_pile * inventory_is_empty
            + successful_dish_pickup
            + object_is_wall * ~object_has_no_ingredients * inventory_is_empty
        )

        successful_indicator_activation = (
            onject_is_button_recipe_indicator
            * inventory_is_empty
            * object_has_no_ingredients
        )

        # print("successful_pickup: ", successful_pickup)
        # print("object_is_pile: ", object_is_pile)
        # print("inventory_is_empty: ", inventory_is_empty)

        pot_full = DynamicObject.ingredient_count(interact_ingredients) == 3
        # print("pot_full: ", pot_full)

        successful_pot_placement = pot_is_idle * inventory_is_ingredient * ~pot_full
        ingredient_selector = inventory | (inventory << 1)
        is_pot_placement_useful = (interact_ingredients & ingredient_selector) < (
            recipe & ingredient_selector
        )
        shaped_reward += (
            successful_pot_placement
            * is_pot_placement_useful
            * jax.lax.select(
                is_pot_placement_useful,
                1,
                -1 if self.negative_rewards else 0,
            )
            * SHAPED_REWARDS["PLACEMENT_IN_POT"]
        )

        successful_drop = (
            object_is_wall * object_has_no_ingredients * ~inventory_is_empty
            + successful_pot_placement
        )
        successful_delivery = object_is_goal * inventory_is_dish
        no_effect = ~successful_pickup * ~successful_drop * ~successful_delivery

        pile_ingredient = (
            object_is_plate_pile * DynamicObject.PLATE
            + object_is_ingredient_pile * StaticObject.get_ingredient(interact_item)
        )
        # print("pile_ingredient: ", pile_ingredient)

        new_ingredients = (
            successful_drop * merged_ingredients + no_effect * interact_ingredients
        )
        pot_full_after_drop = DynamicObject.ingredient_count(new_ingredients) == 3

        successful_pot_start_cooking = (
            pot_is_idle
            * ~object_has_no_ingredients
            * inventory_is_empty
            * self.start_cooking_interaction
        )
        is_pot_start_cooking_useful = interact_ingredients == recipe
        shaped_reward += (
            successful_pot_start_cooking
            * is_pot_start_cooking_useful
            * SHAPED_REWARDS["POT_START_COOKING"]
        )
        auto_cook = pot_is_idle & pot_full_after_drop & ~self.start_cooking_interaction

        use_pot_extra = successful_pot_start_cooking | auto_cook
        new_extra = (
            use_pot_extra * POT_COOK_TIME
            + successful_indicator_activation * INDICATOR_ACTIVATION_TIME
            + ~use_pot_extra * ~successful_indicator_activation * interact_extra
        )

        new_cell = jnp.array([interact_item, new_ingredients, new_extra])

        new_grid = grid.at[fwd_pos.y, fwd_pos.x].set(new_cell)

        new_inventory = (
            successful_pickup * (pile_ingredient + merged_ingredients)
            + no_effect * inventory
        )
        # print("new_inventory: ", new_inventory)
        new_agent = agent.replace(inventory=new_inventory)

        is_correct_recipe = inventory == plated_recipe
        # print("is_correct_recipe: ", is_correct_recipe)

        reward = jnp.array(0, dtype=float)

        # Reward for successful delivery of a dish (negative if the dish is incorrect)
        reward += (
            successful_delivery
            * jax.lax.select(
                is_correct_recipe,
                1,
                -1 if self.negative_rewards else 0,
            )
            * DELIVERY_REWARD
        )

        # Cost for activating a button recipe indicator
        reward -= successful_indicator_activation * INDICATOR_ACTIVATION_COST

        # Plate pickup reward: number of plates in player hands < number ready/cooking/partially full pot
        inventory_is_plate = new_inventory == DynamicObject.PLATE
        successful_plate_pickup = successful_pickup * inventory_is_plate
        num_plates_in_inventory = jnp.sum(all_inventories == DynamicObject.PLATE)
        num_nonempty_pots = jnp.sum(
            (grid[:, :, 0] == StaticObject.POT) & (grid[:, :, 1] != 0)
        )
        is_plate_pickup_useful = num_plates_in_inventory < num_nonempty_pots
        # make sure there are no plates on counters to prevent reward hacking
        no_plates_on_counters = jnp.sum(grid[:, :, 1] == DynamicObject.PLATE) == 0
        shaped_reward += (
            no_plates_on_counters
            * is_plate_pickup_useful
            * successful_plate_pickup
            * SHAPED_REWARDS["PLATE_PICKUP"]
        )

        correct_delivery = successful_delivery & is_correct_recipe
        return (
            new_grid,
            new_agent,
            correct_delivery,
            reward,
            shaped_reward,
            successful_delivery,
        )

    def is_terminal(self, state: State) -> bool:
        """Check whether state is terminal."""
        done_steps = state.time >= self.max_steps
        return done_steps | state.terminal

    def get_eval_solved_rate_fn(self):
        def _fn(ep_stats):
            return ep_stats["return"] > 0

        return _fn

    @property
    def name(self) -> str:
        """Environment name."""
        return "Overcooked V2"

    @property
    def num_actions(self) -> int:
        """Number of actions possible in environment."""
        return len(self.action_set)

    def action_space(self, agent_id="") -> spaces.Discrete:
        """Action space of the environment. Agent_id not used since action_space is uniform for all agents"""
        return spaces.Discrete(len(self.action_set), dtype=jnp.uint32)

    def observation_space(self) -> spaces.Box:
        """Observation space of the environment."""
        return spaces.Box(0, 255, self.obs_shape)

    def state_space(self) -> spaces.Dict:
        """State space of the environment."""
        h = self.height
        w = self.width
        agent_view_size = self.agent_view_size
        return spaces.Dict(
            {
                "agent_pos": spaces.Box(0, max(w, h), (2,), dtype=jnp.uint32),
                "agent_dir": spaces.Discrete(4),
                "goal_pos": spaces.Box(0, max(w, h), (2,), dtype=jnp.uint32),
                "maze_map": spaces.Box(
                    0,
                    255,
                    (w + agent_view_size, h + agent_view_size, 3),
                    dtype=jnp.uint32,
                ),
                "time": spaces.Discrete(self.max_steps),
                "terminal": spaces.Discrete(2),
            }
        )
