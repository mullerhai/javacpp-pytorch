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

package org.bytedeco.pytorch.rl.bullet3.collision.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionObjectWrapper;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionAlgorithm;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btManifoldPoint;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold;

/**
 * <p>This concrete implementation provides common functionality
 * for collecting statistics, debugging, and analyzing collision
 * detection results.</p>
 *
 * <p>Usage example:</p>
 *
 * <pre>{@code
 * btCollisionAlgorithmResultVisitor visitor = new btCollisionAlgorithmResultVisitor();
 * visitor.setCollectStatistics(true);
 * for (btCollisionAlgorithm algo : algorithms) {
 *     algo.accept(visitor, body0Wrap, body1Wrap);
 * }
 * System.out.println("Total contacts: " + visitor.getTotalContacts());
 * }</pre>
 *
 * @see btCollisionAlgorithmVisitor
 */
public final class btCollisionAlgorithmResultVisitor
        implements btCollisionAlgorithmVisitor {

    /** Total number of contacts found */
    private int m_totalContacts = 0;

    /** Number of manifolds processed */
    private int m_numManifolds = 0;

    /** Number of algorithms visited */
    private int m_numVisited = 0;

    /** Maximum penetration depth found */
    private double m_maxPenetration = 0.0;

    /** Whether to collect detailed statistics */
    private boolean m_collectStatistics = false;

    /** Whether to abort on first contact */
    private boolean m_abortOnFirstContact = false;

    /** Whether to skip duplicate manifolds */
    private boolean m_skipDuplicates = true;

    /** Track visited manifolds to detect duplicates */
    private java.util.Set<Object> m_visitedManifolds = new java.util.HashSet<>();

    /** Current traversal depth */
    private int m_traversalDepth = 0;

    /**
     * Default constructor.
     */
    public btCollisionAlgorithmResultVisitor() {
    }

    /**
     * Constructor with configuration.
     *
     * @param collectStatistics Whether to collect statistics
     */
    public btCollisionAlgorithmResultVisitor(boolean collectStatistics) {
        m_collectStatistics = collectStatistics;
    }

    @Override
    public VisitResult visit(btCollisionAlgorithm algorithm,
                             btCollisionObjectWrapper body0Wrap,
                             btCollisionObjectWrapper body1Wrap) {
        m_numVisited++;

        if (algorithm instanceof btDiscreteCollisionAlgorithmBase) {
            btDiscreteCollisionAlgorithmBase base =
                (btDiscreteCollisionAlgorithmBase) algorithm;

            btPersistentManifold manifold = base.getManifold();
            if (manifold != null) {
                processManifold(manifold, body0Wrap, body1Wrap);
            }
        }

        if (m_abortOnFirstContact && m_totalContacts > 0) {
            return VisitResult.ABORT;
        }

        return VisitResult.CONTINUE;
    }

    @Override
    public void onTraversalBegin() {
        reset();
    }

    @Override
    public void onTraversalEnd(int numVisited) {
        if (m_collectStatistics && isDebugEnabled()) {
            logStatistics();
        }
    }

    @Override
    public int getTraversalDepth() {
        return m_traversalDepth;
    }

    @Override
    public void reset() {
        m_totalContacts = 0;
        m_numManifolds = 0;
        m_numVisited = 0;
        m_maxPenetration = 0.0;
        m_visitedManifolds.clear();
    }

    /**
     * Process a manifold and extract information.
     */
    private void processManifold(btPersistentManifold manifold,
                                 btCollisionObjectWrapper body0Wrap,
                                 btCollisionObjectWrapper body1Wrap) {
        // Check for duplicates if needed
        if (m_skipDuplicates) {
            if (m_visitedManifolds.contains(manifold)) {
                return;
            }
            m_visitedManifolds.add(manifold);
        }

        m_numManifolds++;

        int numContacts = manifold.getNumContacts();
        m_totalContacts += numContacts;

        // Process each contact point
        for (int i = 0; i < numContacts; i++) {
            btManifoldPoint pt = manifold.getContactPoint(i);
            if (pt != null && m_collectStatistics) {
                double distance = pt.getDistance();
                if (distance < m_maxPenetration) {
                    m_maxPenetration = distance;
                }
            }
        }
    }

    /**
     * Get the total number of contacts found.
     *
     * @return Total contact count
     */
    public int getTotalContacts() {
        return m_totalContacts;
    }

    /**
     * Get the number of manifolds processed.
     *
     * @return Number of manifolds
     */
    public int getNumManifolds() {
        return m_numManifolds;
    }

    /**
     * Get the number of algorithms visited.
     *
     * @return Number of algorithms
     */
    public int getNumVisited() {
        return m_numVisited;
    }

    /**
     * Get the maximum penetration depth found.
     *
     * @return Maximum penetration (negative for deepest)
     */
    public double getMaxPenetration() {
        return m_maxPenetration;
    }

    /**
     * Get the average contacts per manifold.
     *
     * @return Average contacts, or 0 if no manifolds
     */
    public double getAverageContactsPerManifold() {
        return m_numManifolds > 0 ? (double) m_totalContacts / m_numManifolds : 0.0;
    }

    /**
     * Enable or disable statistics collection.
     *
     * @param collect true to collect statistics
     * @return This visitor for method chaining
     */
    public btCollisionAlgorithmResultVisitor setCollectStatistics(boolean collect) {
        m_collectStatistics = collect;
        return this;
    }

    /**
     * Enable or disable abort on first contact.
     *
     * @param abort true to abort on first contact
     * @return This visitor for method chaining
     */
    public btCollisionAlgorithmResultVisitor setAbortOnFirstContact(boolean abort) {
        m_abortOnFirstContact = abort;
        return this;
    }

    /**
     * Enable or disable duplicate manifold skipping.
     *
     * @param skip true to skip duplicates
     * @return This visitor for method chaining
     */
    public btCollisionAlgorithmResultVisitor setSkipDuplicates(boolean skip) {
        m_skipDuplicates = skip;
        return this;
    }

    /**
     * Log statistics to debug output.
     */
    private void logStatistics() {
        System.out.println("Collision Statistics:");
        System.out.println("  Algorithms visited: " + m_numVisited);
        System.out.println("  Manifolds processed: " + m_numManifolds);
        System.out.println("  Total contacts: " + m_totalContacts);
        System.out.println("  Avg contacts/manifold: " + getAverageContactsPerManifold());
        System.out.println("  Max penetration: " + m_maxPenetration);
    }

    /**
     * Check if debug output is enabled.
     */
    private boolean isDebugEnabled() {
        return btNarrowphaseConfig.ENABLE_DEBUG_OUTPUT;
    }

    /**
     * Create a summary string of the statistics.
     *
     * @return Statistics summary
     */
    public String getStatisticsSummary() {
        return String.format(
            "Collision Statistics: %d algorithms, %d manifolds, %d contacts (avg %.1f/manifold, maxPen %.4f)",
            m_numVisited, m_numManifolds, m_totalContacts,
            getAverageContactsPerManifold(), m_maxPenetration
        );
    }

    @Override
    public String toString() {
        return "btCollisionAlgorithmResultVisitor{" +
               "totalContacts=" + m_totalContacts +
               ", numManifolds=" + m_numManifolds +
               ", numVisited=" + m_numVisited +
               ", maxPenetration=" + m_maxPenetration +
               '}';
    }
}
