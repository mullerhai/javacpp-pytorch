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
package org.bytedeco.pytorch.rl.gymnasium.render;

import org.bytedeco.pytorch.rl.pygame.color.Color;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Blackjack Pygame renderer — a 1:1 port of
 * {@code gymnasium/envs/toy_text/blackjack.py}'s {@code draw_table()}.
 *
 * <p>★ V5 (asset parity) ★ — the table felt, the labels, the digits and
 * the playing cards are the very same PNG files Python loads from
 * {@code img/blackjack/}, so the rendered frames are pixel-comparable with
 * Python's {@code rgb_array} output.</p>
 *
 * <p>Python's geometry:</p>
 *
 * <pre>{@code
 * SCREEN_SIZE         = (384, 376)
 * FELT_COLOR          = (196, 216, 158)
 * DEALER_LABEL_POS    = (40, 32)
 * DEALER_CARD_POS     = (96, 72)
 * HIDDEN_CARD_POS     = (208, 72)
 * PLAYER_LABEL_POS    = (40, 208)
 * PLAYER_SUM_TOP      = 248
 * USABLE_ACE_TOP      = 328
 * LABEL_DIGIT_GAP     = 12
 * SMALL_DIGIT_GAP     = 4
 * BIG_DIGIT_GAP       = 12
 * ART_PIXEL           = 4
 * }</pre>
 */
public class BlackjackRenderer extends GymRenderer {

    /** Python's {@code SCREEN_SIZE}. */
    private static final int SCREEN_WIDTH = 384;
    private static final int SCREEN_HEIGHT = 376;

    /** Python's {@code FELT_COLOR}. */
    private static final Color FELT_COLOR = new Color(196, 216, 158);

    /** Python's {@code DEALER_LABEL_POS}. */
    private static final int DEALER_LABEL_X = 40;
    private static final int DEALER_LABEL_Y = 32;

    /** Python's {@code DEALER_CARD_POS}. */
    private static final int DEALER_CARD_X = 96;
    private static final int DEALER_CARD_Y = 72;

    /** Python's {@code HIDDEN_CARD_POS}. */
    private static final int HIDDEN_CARD_X = 208;
    private static final int HIDDEN_CARD_Y = 72;

    /** Python's {@code PLAYER_LABEL_POS}. */
    private static final int PLAYER_LABEL_X = 40;
    private static final int PLAYER_LABEL_Y = 208;

    /** Python's {@code PLAYER_SUM_TOP}. */
    private static final int PLAYER_SUM_TOP = 248;

    /** Python's {@code USABLE_ACE_TOP}. */
    private static final int USABLE_ACE_TOP = 328;

    /** Python's {@code LABEL_DIGIT_GAP}. */
    private static final int LABEL_DIGIT_GAP = 12;

    /** Python's {@code SMALL_DIGIT_GAP}. */
    private static final int SMALL_DIGIT_GAP = 4;

    /** Python's {@code BIG_DIGIT_GAP}. */
    private static final int BIG_DIGIT_GAP = 12;

    /** Python's {@code ART_PIXEL}. */
    private static final int ART_PIXEL = 4;

    /** The player's hand total. */
    private int playerSum;

    /** The dealer's face-up card value. */
    private int dealerCardValue;

    /** Whether the player holds a usable ace. */
    private boolean usableAce;

    /** The dealer's face-up card, e.g. {@code "KS"}. */
    private String dealerCard = "";

    /**
     * Create the renderer.
     *
     * @param renderMode {@code "human"}, {@code "rgb_array"} or null
     */
    public BlackjackRenderer(String renderMode) {
        super(renderMode);
    }

    @Override
    public int getScreenWidth() {
        return SCREEN_WIDTH;
    }

    @Override
    public int getScreenHeight() {
        return SCREEN_HEIGHT;
    }

    @Override
    public int getRenderFps() {
        return 4;
    }

    /**
     * Set the table state to draw.
     *
     * @param playerSum      the player's hand total
     * @param dealerCardValue the dealer's face-up card value
     * @param usableAce      whether the player holds a usable ace
     * @param dealerCard     the dealer's face-up card, e.g. {@code "KS"}
     */
    public void setState(int playerSum, int dealerCardValue, boolean usableAce, String dealerCard) {
        this.playerSum = playerSum;
        this.dealerCardValue = dealerCardValue;
        this.usableAce = usableAce;
        this.dealerCard = dealerCard == null ? "" : dealerCard;
    }

    @Override
    protected void drawFrame() {
        Surface surf = new Surface(SCREEN_WIDTH, SCREEN_HEIGHT);
        surf.fill(FELT_COLOR);

        // Python: `surface.blit(load("label_dealer"), DEALER_LABEL_POS)`
        Surface dealerLabel = asset("toy_text/blackjack/label_dealer.png");
        blit(surf, dealerLabel, DEALER_LABEL_X, DEALER_LABEL_Y);

        // Python:
        //   blit_digits(dealer_card_value, "small", SMALL_DIGIT_GAP,
        //                (DEALER_LABEL_POS[0] + dealer_label.get_width()
        //                 + LABEL_DIGIT_GAP, DEALER_LABEL_POS[1]))
        int digitsX = DEALER_LABEL_X + (dealerLabel == null ? 0 : dealerLabel.get_width())
                + LABEL_DIGIT_GAP;
        blitDigits(surf, dealerCardValue, "small", SMALL_DIGIT_GAP, digitsX, DEALER_LABEL_Y);

        // Python: `surface.blit(load(f"card_{dealer_card}"), DEALER_CARD_POS)`
        blit(surf, asset("toy_text/blackjack/card_" + dealerCard + ".png"),
                DEALER_CARD_X, DEALER_CARD_Y);

        // Python: `surface.blit(load("card_back"), HIDDEN_CARD_POS)`
        blit(surf, asset("toy_text/blackjack/card_back.png"), HIDDEN_CARD_X, HIDDEN_CARD_Y);

        // Python: `surface.blit(load("label_player"), PLAYER_LABEL_POS)`
        blit(surf, asset("toy_text/blackjack/label_player.png"),
                PLAYER_LABEL_X, PLAYER_LABEL_Y);

        // Python:
        //   digits = str(int(player_sum))
        //   digit_width = load("digit_big_0").get_width()
        //   sum_width = len(digits) * digit_width + (len(digits) - 1) * BIG_DIGIT_GAP
        //   blit_digits(player_sum, "big", BIG_DIGIT_GAP,
        //                (centred_x(sum_width), PLAYER_SUM_TOP))
        String digits = Integer.toString((int) playerSum);
        Surface bigZero = asset("toy_text/blackjack/digit_big_0.png");
        int digitWidth = bigZero == null ? 0 : bigZero.get_width();
        int sumWidth = digits.length() * digitWidth + (digits.length() - 1) * BIG_DIGIT_GAP;
        blitDigits(surf, playerSum, "big", BIG_DIGIT_GAP,
                centredX(sumWidth), PLAYER_SUM_TOP);

        // Python:
        //   if usable_ace:
        //       usable_ace_label = load("label_usable_ace")
        //       surface.blit(usable_ace_label,
        //                    (centred_x(usable_ace_label.get_width()),
        //                     USABLE_ACE_TOP))
        if (usableAce) {
            Surface aceLabel = asset("toy_text/blackjack/label_usable_ace.png");
            if (aceLabel != null) {
                blit(surf, aceLabel, centredX(aceLabel.get_width()), USABLE_ACE_TOP);
            }
        }

        screen.blit(surf, 0, 0);
    }

    /**
     * Python's {@code blit_digits}.
     *
     * <pre>{@code
     * def blit_digits(number, size, gap, pos):
     *     x, y = pos
     *     for digit in str(int(number)):
     *         img = load(f"digit_{size}_{digit}")
     *         surface.blit(img, (x, y))
     *         x += img.get_width() + gap
     * }</pre>
     *
     * @param surf the target surface
     * @param number the number to draw
     * @param size {@code "small"} or {@code "big"}
     * @param gap the gap between the digits in pixels
     * @param x the left edge
     * @param y the top edge
     */
    private static void blitDigits(Surface surf, int number, String size, int gap, int x, int y) {
        String digits = Integer.toString((int) number);
        int cursor = x;
        for (int i = 0; i < digits.length(); i++) {
            Surface img = asset("toy_text/blackjack/digit_" + size + "_"
                    + (digits.charAt(i) - '0') + ".png");
            if (img == null) {
                continue;
            }
            blit(surf, img, cursor, y);
            cursor += img.get_width() + gap;
        }
    }

    /**
     * Python's {@code centred_x}.
     *
     * <pre>{@code
     * def centred_x(width):
     *     return (SCREEN_SIZE[0] - width) // 2 // ART_PIXEL * ART_PIXEL
     * }</pre>
     *
     * @param width the width of the artwork
     * @return the left edge that centres the artwork
     */
    private static int centredX(int width) {
        return (SCREEN_WIDTH - width) / 2 / ART_PIXEL * ART_PIXEL;
    }

    /**
     * Load an asset, returning {@code null} when it is unavailable.
     *
     * @param path the path below the assets root
     * @return the surface or null
     */
    private static Surface asset(String path) {
        try {
            return GymAssets.load(path);
        } catch (java.io.IOException e) {
            return null;
        }
    }

    /**
     * Blit a surface, ignoring a missing source.
     *
     * @param dst   the destination
     * @param src   the source
     * @param destX the destination x
     * @param destY the destination y
     */
    private static void blit(Surface dst, Surface src, int destX, int destY) {
        if (src != null) {
            dst.blit(src, destX, destY);
        }
    }
}
