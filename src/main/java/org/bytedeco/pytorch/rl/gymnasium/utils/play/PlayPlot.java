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
package org.bytedeco.pytorch.rl.gymnasium.utils.play;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/**
 * Provides a callback to create live plots of arbitrary metrics when playing
 * an environment.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/utils/play.py}
 * {@code class PlayPlot}:</p>
 *
 * <pre>{@code
 * class PlayPlot:
 *     data_callback: Callable[..., Iterable[float]]
 *     horizon_timesteps: int
 *     plot_names: list[str]
 *     t: int
 *     cur_plot: list[PathCollection | None]
 *     data: list[deque[float]]
 *
 *     def __init__(self, callback, horizon_timesteps, plot_names):
 *         self.data_callback = callback
 *         self.horizon_timesteps = horizon_timesteps
 *         self.plot_names = plot_names
 *
 *         num_plots = len(self.plot_names)
 *         self.fig, ax = plt.subplots(num_plots)
 *         self.ax = [ax] if num_plots == 1 else ax
 *         for axis, name in zip(self.ax, plot_names, strict=True):
 *             axis.set_title(name)
 *         self.t = 0
 *         self.cur_plot = [None for _ in range(num_plots)]
 *         self.data = [deque(maxlen=horizon_timesteps) for _ in range(num_plots)]
 *
 *     def callback(self, obs_t, obs_tp1, action, rew, terminated, truncated, info) -> None:
 *         points = self.data_callback(obs_t, obs_tp1, action, rew, terminated, truncated, info)
 *         for point, data_series in zip(points, self.data, strict=True):
 *             data_series.append(point)
 *         self.t += 1
 *
 *         xmin, xmax = max(0, self.t - self.horizon_timesteps), self.t
 *
 *         for i, plot in enumerate(self.cur_plot):
 *             if plot is not None:
 *                 plot.remove()
 *             self.cur_plot[i] = self.ax[i].scatter(range(xmin, xmax), list(self.data[i]), c="blue")
 *             self.ax[i].set_xlim(xmin, xmax)
 * }</pre>
 *
 * <p>★ Java note ★ — upstream renders the live plot with
 * {@code matplotlib}.  The Java port keeps the <b>data bookkeeping</b>
 * identical (the sliding windows, the timestep counter and the x-range) and
 * exposes the collected series through {@link #getData(int)} so that any
 * plotting backend can be plugged in.  The {@link #setPlotRenderer(Runnable)}
 * hook lets a deployment install a renderer that is called after every
 * update.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class PlayPlot<ObsType, ActType> {

    /** The function computing the metrics from an environment transition. */
    private final Function<Transition<ObsType, ActType>, List<Double>> dataCallback;

    /** The time horizon used for the live plots. */
    private final int horizonTimesteps;

    /** The plot titles. */
    private final List<String> plotNames;

    /** The number of elapsed steps. */
    private int t;

    /** The collected series, one sliding window per metric. */
    private final List<Deque<Double>> data;

    /** The renderer invoked after every update. */
    private Runnable plotRenderer;

    /**
     * The environment transition passed to the data callback.
     *
     * @param <ObsType> the observation type
     * @param <ActType> the action type
     * @param obsT the observation before the action
     * @param obsTp1 the observation after the action
     * @param action the executed action
     * @param reward the received reward
     * @param terminated whether the environment terminated
     * @param truncated whether the environment truncated
     * @param info the debug info
     */
    public record Transition<ObsType, ActType>(
            ObsType obsT,
            ObsType obsTp1,
            ActType action,
            double reward,
            boolean terminated,
            boolean truncated,
            Map<String, Object> info) {
    }

    /**
     * Create a play plot.
     *
     * @param callback the function computing the metrics; it must return one
     *                value per plot name
     * @param horizonTimesteps the time horizon used for the live plots
     * @param plotNames the plot titles
     * @throws IllegalArgumentException if the number of plot names does not
     *                                  match the callback's output length
     */
    public PlayPlot(Function<Transition<ObsType, ActType>, List<Double>> callback,
                    int horizonTimesteps,
                    List<String> plotNames) {
        if (callback == null) {
            throw new IllegalArgumentException("callback cannot be null");
        }
        if (plotNames == null) {
            throw new IllegalArgumentException("plotNames cannot be null");
        }
        if (horizonTimesteps <= 0) {
            throw new IllegalArgumentException(
                    "horizon_timesteps must be positive, got " + horizonTimesteps);
        }
        this.dataCallback = callback;
        this.horizonTimesteps = horizonTimesteps;
        this.plotNames = new ArrayList<>(plotNames);

        this.data = new ArrayList<>(this.plotNames.size());
        for (int i = 0; i < this.plotNames.size(); i++) {
            this.data.add(new ArrayDeque<>(horizonTimesteps));
        }
    }

    /**
     * Set the renderer invoked after every update.
     *
     * @param plotRenderer the renderer, or {@code null} for none
     */
    public void setPlotRenderer(Runnable plotRenderer) {
        this.plotRenderer = plotRenderer;
    }

    /**
     * The callback that computes the metrics and adds them to the plots.
     *
     * <p>★ Python parity ★ — direct port of {@code PlayPlot.callback}.</p>
     *
     * @param obsT the observation at time step {@code t}
     * @param obsTp1 the observation at time step {@code t + 1}
     * @param action the executed action
     * @param reward the received reward
     * @param terminated whether the environment terminated
     * @param truncated whether the environment truncated
     * @param info the debug info
     */
    public void callback(ObsType obsT, ObsType obsTp1, ActType action, double reward,
                         boolean terminated, boolean truncated, Map<String, Object> info) {
        List<Double> points = dataCallback.apply(
                new Transition<>(obsT, obsTp1, action, reward, terminated, truncated, info));
        if (points == null) {
            return;
        }
        if (points.size() != plotNames.size()) {
            throw new IllegalArgumentException(
                    "The callback returned " + points.size() + " metrics but there are "
                            + plotNames.size() + " plot names.");
        }
        for (int i = 0; i < points.size(); i++) {
            data.get(i).add(points.get(i));
        }
        t++;

        if (plotRenderer != null) {
            plotRenderer.run();
        }
    }

    /**
     * The x-range of the current view.
     *
     * <p>★ Python parity ★ — {@code xmin, xmax = max(0, t - horizon), t}.</p>
     *
     * @return the {@code {xmin, xmax}} pair
     */
    public int[] getXRange() {
        return new int[]{Math.max(0, t - horizonTimesteps), t};
    }

    /**
     * The collected series of one metric.
     *
     * @param index the metric index
     * @return the sliding window of values
     */
    public List<Double> getData(int index) {
        return new ArrayList<>(data.get(index));
    }

    /**
     * All the collected series.
     *
     * @return one sliding window per metric
     */
    public List<List<Double>> getAllData() {
        List<List<Double>> out = new ArrayList<>(data.size());
        for (Deque<Double> series : data) {
            out.add(new ArrayList<>(series));
        }
        return out;
    }

    /**
     * The number of elapsed steps.
     *
     * @return the timestep counter
     */
    public int getT() {
        return t;
    }

    /**
     * The time horizon used for the live plots.
     *
     * @return the horizon
     */
    public int getHorizonTimesteps() {
        return horizonTimesteps;
    }

    /**
     * The plot titles.
     *
     * @return the plot names
     */
    public List<String> getPlotNames() {
        return new ArrayList<>(plotNames);
    }
}
