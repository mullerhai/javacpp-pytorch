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
package org.bytedeco.pytorch.rl.gymnasium.envs.box2d;

import org.bytedeco.box2d.b2Body;
import org.bytedeco.box2d.b2BodyDef;
import org.bytedeco.box2d.b2CircleShape;
import org.bytedeco.box2d.b2FixtureDef;
import org.bytedeco.box2d.b2PolygonShape;
import org.bytedeco.box2d.b2Vec2;
import org.bytedeco.box2d.b2World;

/**
 * Smoke test for the Box2D JavaCPP bindings.
 *
 * <p>Drops a circle onto the ground and steps the solver, printing the
 * body's height after every step.  It proves three things at once:</p>
 *
 * <ol>
 *   <li>the JNI shim loads and the native library resolves,</li>
 *   <li>the transpiled API is usable from Java, and</li>
 *   <li>the solver actually integrates the rigid-body dynamics (the ball
 *       must fall and come to rest on the ground).</li>
 * </ol>
 */
public final class Box2DBindingCheck {

    /** This class is a static utility and cannot be instantiated. */
    private Box2DBindingCheck() {
    }

    /**
     * Run the smoke test.
     *
     * @param args ignored
     */
    public static void main(String[] args) {
        b2World world = new b2World(new b2Vec2(0f, -10f));

        // The ground: a static box whose top surface sits at y = 0.
        b2BodyDef groundDef = new b2BodyDef();
        b2Body ground = world.CreateBody(groundDef);
        b2PolygonShape groundShape = new b2PolygonShape();
        groundShape.SetAsBox(50f, 10f, new b2Vec2(0f, -10f), 0f);
        ground.CreateFixture(groundShape, 0f);

        // The ball: a dynamic circle at y = 10.
        b2BodyDef ballDef = new b2BodyDef();
        ballDef.type(org.bytedeco.box2d.global.box2d.b2_dynamicBody);
        ballDef._position(new b2Vec2(0f, 10f));
        b2Body ball = world.CreateBody(ballDef);

        b2CircleShape ballShape = new b2CircleShape();
        ballShape.m_radius(1f);
        b2FixtureDef fixtureDef = new b2FixtureDef();
        fixtureDef.shape(ballShape);
        fixtureDef.density(1f);
        fixtureDef.friction(0.3f);
        fixtureDef.restitution(0.5f);
        ball.CreateFixture(fixtureDef);

        System.out.printf("ball mass = %.6f%n", ball.GetMass());
        System.out.println("step  |     x      |      y      |   vy");
        System.out.println("------+------------+------------+-------------");

        // The ball starts at y = 10 with radius 1.  It must fall under
        // gravity (reaching the ground at y = 1) and then bounce back up
        // again, because the fixture has a restitution of 0.5.
        float minY = Float.MAX_VALUE;
        float lastY = Float.NaN;
        boolean bounced = false;
        for (int i = 0; i < 120; i++) {
            world.Step(1f / 60f, 8, 3);
            b2Vec2 pos = ball.GetPosition();
            float x = pos.x();
            float y = pos.y();
            float vy = ball.GetLinearVelocity().y();
            if (i % 10 == 0 || i < 3) {
                System.out.printf("%5d | %10.6f | %10.6f | %11.6f%n", i, x, y, vy);
            }
            minY = Math.min(minY, y);
            if (i > 0 && vy > 0f) {
                bounced = true;
            }
            lastY = y;
        }

        boolean ok = minY < 1.5f && minY > 0.5f && bounced && lastY > minY;
        System.out.println();
        System.out.printf("min y = %.6f (expected ~1.0), final y = %.6f%n", minY, lastY);
        System.out.println(ok ? "BOX2D BINDINGS OK" : "BOX2D BINDINGS FAILED");
        if (!ok) {
            System.exit(1);
        }
    }
}
