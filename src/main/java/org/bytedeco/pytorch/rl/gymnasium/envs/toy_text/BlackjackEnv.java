/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.toy_text;

import java.util.*;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Tuple;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvContext;

/**
 * Blackjack is a card game where the goal is to beat the dealer by obtaining cards
 * that sum to closer to 21 (without going over 21) than the dealer's cards.
 *
 * <p>
 * The game starts with the dealer having one face up and one face down card,
 * while the player has two face up cards. All cards are drawn from an infinite deck
 * (i.e., with replacement).
 *
 * <p>
 * Card values:
 * <ul>
 *   <li>Face cards (Jack, Queen, King) = 10</li>
 *   <li>Aces = 1 or 11 (automatically chosen)</li>
 *   <li>Numerical cards (2-10) = face value</li>
 * </ul>
 *
 * <h2>Action Space</h2>
 * <ul>
 *   <li>0: Stick - stop drawing cards</li>
 *   <li>1: Hit - draw another card</li>
 * </ul>
 *
 * <h2>Observation Space</h2>
 * A tuple of (player_sum, dealer_card, usable_ace):
 * <ul>
 *   <li>player_sum: 4-21 (player's current sum)</li>
 *   <li>dealer_card: 1-10 (dealer's showing card)</li>
 *   <li>usable_ace: 0 or 1 (whether player has a usable ace)</li>
 * </ul>
 *
 * <h2>Rewards</h2>
 * <ul>
 *   <li>Win: +1</li>
 *   <li>Lose: -1</li>
 *   <li>Draw: 0</li>
 *   <li>Natural blackjack: +1.5 (if natural=true)</li>
 * </ul>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * try (Env<int[], Integer> env = new BlackjackEnv(null, false, false)) {
 *     ObsResult<int[]> result = env.reset(42, null);
 *     int[] obs = result.observation();
 *
 *     for (int step = 0; step < 100; step++) {
 *         int action = env.getActionSpace().sample(); // 0=stick, 1=hit
 *         StepResult<int[]> stepResult = env.step(action);
 *
 *         if (stepResult.terminated()) {
 *             System.out.println("Episode finished! Reward: " + stepResult.reward());
 *             env.reset(-1, null);
 *         }
 *     }
 * }
 * }</pre>
 *
 * @see <a href="https://gymnasium.farama.org/environments/toy_text/blackjack/">Gymnasium Blackjack</a>
 */
public class BlackjackEnv implements Env<int[], Integer> {
    /**
     * Get the string representation of this environment.
     *
     * <p>★ Python parity ★ — direct port of {@code Env.__str__}:</p>
     *
     * <pre>{@code
     * def __str__(self) -> str:
     *     if self.spec is None:
     *         return f"<{type(self).__name__} instance>"
     *     else:
     *         return f"<{type(self).__name__}<{self.spec.id}>>"
     * }</pre>
     *
     * <p>★ Java note ★ — Java forbids an interface from providing a default
     * {@code toString()}, so the shared implementation lives in
     * {@link Env#envToString()} and this method delegates to it.</p>
     *
     * @return a string identifying the environment
     */
    @Override
    public String toString() {
        return envToString();
    }


    /** Action: Stick */
    public static final int STICK = 0;
    
    /** Action: Hit */
    public static final int HIT = 1;

    /** Deck values: 1 (Ace), 2-10, and 10 (J/Q/K) */
    private static final int[] DECK = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10};

    /** Action space: Stick or Hit */
    private final Discrete actionSpace;

    /** Observation space: (player_sum, dealer_card, usable_ace) */
    private final Tuple observationSpace;

    /** Natural blackjack rule flag */
    private final boolean natural;

    /** SAB (Sutton and Barto) rule flag */
    private final boolean sab;

    /** Render mode */
    private final String renderMode;

    /**
     * Random number generator — NumPy's PCG64 via {@link EnvContext}.
     *
     * <p>★ V5 (Python parity): the previous Java port used
     * {@code java.util.Random}, whose stream is completely different from
     * NumPy's, so the dealt cards never matched.</p>
     */
    private EnvContext ctx;

    /** Player's hand */
    private List<Integer> player;

    /** Dealer's hand */
    private List<Integer> dealer;

    /** Environment metadata */
    private Map<String, Object> metadata;

    /**
     * The Pygame renderer used for the {@code "human"} / {@code "rgb_array"} modes.
     */
    private org.bytedeco.pytorch.rl.gymnasium.render.BlackjackRenderer renderer;

    /**
     * Create a Blackjack environment.
     *
     * @param renderMode Render mode ("human", "rgb_array", or null)
     * @param natural Whether to give +1.5 reward for natural blackjack
     * @param sab Whether to follow Sutton and Barto rules exactly
     */
    public BlackjackEnv(String renderMode, boolean natural, boolean sab) {
        this.renderMode = renderMode;
        this.natural = natural;
        this.sab = sab;

        // Action space: Stick (0) or Hit (1)
        this.actionSpace = new Discrete(2);
        
        // Observation space: (player_sum, dealer_card, usable_ace)
        this.observationSpace = new Tuple(new Space<?>[]{
            new Discrete(32),  // Player sum: 0-31
            new Discrete(11),  // Dealer card: 0-10 (1=Ace, 10=Ten)
            new Discrete(2)   // Usable ace: 0 or 1
        });

        this.metadata = Map.of(
            "render_modes", List.of("human", "rgb_array"),
            "render_fps", 4
        );

        // ★ Python's `np_random` (PCG64) — unseeded until the first
        // `reset(seed=...)`.
        this.ctx = new EnvContext();
    }

    /**
     * Create a Blackjack environment with default settings.
     */
    public BlackjackEnv() {
        this(null, false, false);
    }

    /** The card suits Python draws from: {@code ["C", "D", "H", "S"]}. */
    private static final String[] SUITS = {"C", "D", "H", "S"};

    /**
     * The suit of the dealer's top card.
     *
     * <p>★ Python's {@code reset()} draws this with
     * {@code self.np_random.choice(suits)} — <b>four</b> more RNG words
     * (one for the suit and possibly three for the face-card value).  The
     * Java port omitted those draws, so the RNG streams diverged at the very
     * first {@code step()}.</p>
     */
    private String dealerTopCardSuit;

    /** The textual value of the dealer's top card ("A", "2".."10", "J"/"Q"/"K"). */
    private String dealerTopCardValueStr;

    /**
     * Draw a card from the deck.
     */
    /**
     * Python's {@code draw_card}: {@code int(np_random.choice(deck))}.
     *
     * <p>★ NumPy's unweighted {@code choice} on a 1-D array is implemented as
     * {@code integers(0, n)} — a single Lemire-bounded draw — <i>not</i> as
     * a permutation-based pick.  Using the wrong one shifts the stream.</p>
     */
    private int drawCard() {
        int index = ctx.choice(DECK.length);
        return DECK[index];
    }

    /**
     * Draw two cards for a hand.
     */
    private List<Integer> drawHand() {
        List<Integer> hand = new ArrayList<>(2);
        hand.add(drawCard());
        hand.add(drawCard());
        return hand;
    }

    /**
     * Check if hand has a usable ace (an ace that can be counted as 11 without busting).
     */
    private boolean hasUsableAce(List<Integer> hand) {
        if (!hand.contains(1)) {
            return false;
        }
        int sum = sumHand(hand);
        return sum + 10 <= 21;
    }

    /**
     * Calculate the hand sum, counting aces optimally.
     *
     * Implementation note: this must NOT call {@link #hasUsableAce(List)}
     * because {@code hasUsableAce} itself calls {@code sumHand} — mutual
     * recursion there would blow the stack. We compute the optimal ace value
     * inline by counting the aces and only flipping one from 1 to 11 when the
     * resulting sum would stay at or below 21.
     */
    private int sumHand(List<Integer> hand) {
        int sum = 0;
        int aceCount = 0;
        for (int card : hand) {
            sum += card;
            if (card == 1) {
                aceCount++;
            }
        }
        // Promote one ace from 1 to 11 (adds 10) only if doing so keeps us <= 21.
        if (aceCount > 0 && sum + 10 <= 21) {
            sum += 10;
        }
        return sum;
    }

    /**
     * Check if the hand is bust (over 21).
     */
    private boolean isBust(List<Integer> hand) {
        return sumHand(hand) > 21;
    }

    /**
     * Calculate the score (0 if bust).
     */
    private int score(List<Integer> hand) {
        if (isBust(hand)) {
            return 0;
        }
        return sumHand(hand);
    }

    /**
     * Check if the hand is a natural blackjack (Ace + 10-value card).
     */
    private boolean isNatural(List<Integer> hand) {
        if (hand.size() != 2) {
            return false;
        }
        int[] sorted = new int[]{hand.get(0), hand.get(1)};
        Arrays.sort(sorted);
        return sorted[0] == 1 && sorted[1] == 10;
    }

    /**
     * Compare two values: returns 1 if a > b, -1 if a < b, 0 if equal.
     */
    private float compare(int a, int b) {
        return a > b ? 1.0f : (a < b ? -1.0f : 0.0f);
    }

    /**
     * Get the observation tuple.
     */
    private int[] getObservation() {
        int playerSum = sumHand(player);
        int dealerCard = dealer.get(0);
        int usableAce = hasUsableAce(player) ? 1 : 0;
        return new int[]{playerSum, dealerCard, usableAce};
    }

    /**
     * Python's {@code _get_obs()} — 1:1 port of
     * {@code gymnasium/envs/toy_text/blackjack.py::_get_obs}.
     *
     * <pre>{@code
     * def _get_obs(self):
     *     # Optimization: Compute sum and usable ace in one pass per step, not two.
     *     player_sum, player_usable_ace = _hand_sum_and_usable_ace(self.player)
     *     return (player_sum, self.dealer[0], player_usable_ace)
     * }</pre>
     *
     * @return {@code (player_sum, dealer_card_value, usable_ace)}
     */
    public int[] getObs() {
        return getObservation();
    }

    @Override
    public StepResult<int[]> step(Integer action) {
        if (action == null) {
            throw new IllegalArgumentException("Action cannot be null");
        }
        if (!actionSpace.contains(action)) {
            throw new IllegalArgumentException("Invalid action: " + action);
        }

        float reward = 0.0f;
        boolean terminated = false;

        if (action == HIT) {
            // Hit: draw a card
            player.add(drawCard());
            
            if (isBust(player)) {
                terminated = true;
                reward = -1.0f;
            }
            // If not bust, continue playing
        } else {
            // Stick: dealer plays and we score
            terminated = true;
            
            // Dealer draws until sum >= 17
            while (sumHand(dealer) < 17) {
                dealer.add(drawCard());
            }
            
            // Calculate reward
            int playerScore = score(player);
            int dealerScore = score(dealer);
            
            reward = compare(playerScore, dealerScore);
            
            // Handle SAB (Sutton and Barto) rules
            if (sab) {
                if (isNatural(player) && !isNatural(dealer)) {
                    // Player automatically wins with natural
                    reward = 1.0f;
                }
            } else if (natural && isNatural(player) && reward == 1.0f) {
                // Natural blackjack bonus (legacy rule)
                reward = 1.5f;
            }
        }

        // ★ Python parity ★ — upstream returns a fresh `{}` on every call;
        // a shared immutable `Map.of()` would trip the passive checker's
        // data-reuse warning.
        return new StepResult<>(
                getObservation(),
                reward,
                terminated,
                false,  // truncated
                new java.util.LinkedHashMap<>() // info
        );
    }

    @Override
    public ObsResult<int[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }

        // Deal initial hands
        // Python: `self.dealer = draw_hand(self.np_random)` then
        //          `self.player = draw_hand(self.np_random)`
        dealer = drawHand();
        player = drawHand();

        int dealerCardValue = getObservation()[1];

        // Python: `self.dealer_top_card_suit = self.np_random.choice(suits)`
        dealerTopCardSuit = SUITS[ctx.choice(SUITS.length)];

        if (dealerCardValue == 1) {
            dealerTopCardValueStr = "A";
        } else if (dealerCardValue == 10) {
            // Python: `self.dealer_top_card_value_str = self.np_random.choice(["J", "Q", "K"])`
            String[] faces = {"J", "Q", "K"};
            dealerTopCardValueStr = faces[ctx.choice(faces.length)];
        } else {
            dealerTopCardValueStr = String.valueOf(dealerCardValue);
        }

        ctx.resetSteps();

        // ★ Python parity ★ — a fresh `{}` on every call.
        return new ObsResult<>(getObservation(), new java.util.LinkedHashMap<>());
    }

    @Override
    public Object render() {
        if (renderMode == null) {
            // Python logs a warning and returns `None`.
            return null;
        }

        // ★ Python parity ★ — upstream `blackjack.py`'s `render()` draws the
        // table with the very same PNG assets, then returns the transposed
        // `pixels3d` array:
        //
        //   return np.transpose(
        //       np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2))
        if (renderer == null) {
            renderer = new org.bytedeco.pytorch.rl.gymnasium.render.BlackjackRenderer(renderMode);
        }

        int[] obs = getObservation();
        renderer.setState(obs[0], obs[1], obs[2] != 0,
                dealerTopCardValueStr + dealerTopCardSuit);

        org.bytedeco.pytorch.rl.pygame.surface.Surface surf = renderer.render();
        if ("rgb_array".equals(renderMode) && surf != null) {
            return org.bytedeco.pytorch.rl.gymnasium.render.GymRenderer.surfaceToRgbArray(surf);
        }
        return null;
    }

    @Override
    public void close() {
        // Nothing to clean up
    }

    @Override
    public Space<int[]> getObservationSpace() {
        return observationSpace;
    }

    @Override
    public Space<Integer> getActionSpace() {
        return actionSpace;
    }

    @Override
    public Map<String, Object> getMetadata() {
        return metadata;
    }

    @Override
    public String getRenderMode() {
        return renderMode;
    }

    @Override
    public int[] getRenderFrameSize() {
        org.bytedeco.pytorch.rl.gymnasium.render.BlackjackRenderer r = renderer;
        if (r == null) {
            r = new org.bytedeco.pytorch.rl.gymnasium.render.BlackjackRenderer(renderMode);
        }
        return new int[]{r.getScreenWidth(), r.getScreenHeight()};
    }
}
