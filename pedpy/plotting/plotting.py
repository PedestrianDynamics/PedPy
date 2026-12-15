"""Module containing plotting functionalities."""

# pylint: disable=C0302

import base64
import io
import logging
import re
import warnings
from typing import Any, List, Optional

import matplotlib as mpl
import matplotlib.animation
import matplotlib.artist
import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from PIL import Image
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize, to_rgb
from matplotlib.patches import Polygon
from mpl_toolkits.axes_grid1 import make_axes_locatable
from numpy.typing import NDArray

from pedpy.column_identifier import (
    ACC_COL,
    CUMULATED_COL,
    DENSITY_COL,
    DENSITY_SP1_COL,
    DENSITY_SP2_COL,
    FLOW_COL,
    FLOW_SP1_COL,
    FLOW_SP2_COL,
    FRAME_COL,
    ID_COL,
    INTERSECTION_COL,
    MEAN_SPEED_COL,
    NEIGHBORS_COL,
    NEIGHBOR_ID_COL,
    POLYGON_COL,
    SPEED_COL,
    SPEED_SP1_COL,
    SPEED_SP2_COL,
    TIME_COL,
    X_COL,
    Y_COL,
)
from pedpy.data.geometry import (
    AxisAlignedMeasurementArea,
    MeasurementArea,
    MeasurementLine,
    WalkableArea,
)
from pedpy.data.trajectory_data import TrajectoryData
from pedpy.errors import PedPyRuntimeError, PedPyValueError

_log = logging.getLogger(__name__)

PEDPY_BLUE = (89 / 255, 178 / 255, 216 / 255)
PEDPY_ORANGE = (220 / 255, 160 / 255, 73 / 255)
PEDPY_GREEN = (108 / 255, 190 / 255, 167 / 255)
PEDPY_PETROL = (98 / 255, 190 / 255, 190 / 255)
PEDPY_GREY = (114 / 255, 125 / 255, 139 / 255)
PEDPY_RED = (233 / 255, 117 / 255, 134 / 255)


def _plot_polygon(
    *,
    axes: matplotlib.axes.Axes,
    polygon: shapely.Polygon,
    polygon_color: Any,
    polygon_alpha: float = 1,
    hole_alpha: float = 1,
    zorder: float = 1000,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the shapely polygon (including holes).

    Args:
        polygon (shapely.Polygon): polygon to plot
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will be
            created
        polygon_color (Any): background color of the polygon
        polygon_alpha (float): alpha of the background for the polygon
        hole_alpha (float): alpha of background color for holes
        zorder (float): Specifies the drawing order of the polygon,
            lower values are drawn first

        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        line_color (optional, Any): color of the borders
        line_width (optional, float): line width of the borders
        hole_color (optional, Any): background color of holes


    Returns:
        matplotlib.axes.Axes instance where the polygon is plotted

    """
    # Plot the boundary of the polygon/holes separately to get the same color
    # as the outside as alpha modifies all colors

    line_color = kwargs.pop("line_color", PEDPY_GREY)
    line_width = kwargs.pop("line_width", 1)
    hole_color = kwargs.pop("hole_color", "lightgrey")

    # Plot the exterior of the polygon
    exterior_coords = list(polygon.exterior.coords)

    exterior_polygon_fill = Polygon(
        exterior_coords,
        edgecolor="none",
        facecolor=polygon_color,
        linewidth=line_width,
        alpha=polygon_alpha,
        closed=True,
        zorder=zorder,
    )
    axes.add_patch(exterior_polygon_fill)

    exterior_polygon_border = Polygon(
        exterior_coords,
        edgecolor=line_color,
        facecolor="none",
        linewidth=line_width,
        closed=True,
        zorder=zorder,
    )
    axes.add_patch(exterior_polygon_border)

    # Plot the interiors (holes) of the polygon
    for interior in polygon.interiors:
        interior_coords = list(interior.coords)

        interior_polygon_fill = Polygon(
            interior_coords,
            edgecolor="none",
            facecolor=hole_color,
            linewidth=line_width,
            alpha=hole_alpha,
            closed=True,
            zorder=zorder,
        )
        axes.add_patch(interior_polygon_fill)

        interior_polygon_border = Polygon(
            interior_coords,
            edgecolor=line_color,
            facecolor="none",
            linewidth=line_width,
            alpha=1,
            closed=True,
            zorder=zorder,
        )
        axes.add_patch(interior_polygon_border)

    return axes


def _plot_series(  # pylint: disable=too-many-arguments
    axes: matplotlib.axes.Axes,
    title: str,
    x: pd.Series,
    y: pd.Series,
    color: str,
    line_width: float,
    x_label: str,
    y_label: str,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    axes.set_title(title)
    axes.plot(x, y, color=color, linewidth=line_width, **kwargs)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    return axes


def _plot_multiple_series(  # pylint: disable=too-many-arguments
    axes: matplotlib.axes.Axes,
    title: str,
    x: pd.Series,
    y_s: list[pd.Series],
    colors: list[str],
    labels: list[str],
    line_width: float,
    x_label: str,
    y_label: str,
) -> matplotlib.axes.Axes:
    axes.set_title(title)
    for y, color, label in zip(y_s, colors, labels, strict=False):
        axes.plot(x, y, color=color, label=label, linewidth=line_width)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    axes.legend()
    return axes


def plot_speed_at_line(
    *,
    speed_at_line: pd.DataFrame,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the speed of both species and the total speed at the line.

    Args:
        speed_at_line(pd.DataFrame): DataFrame containing information on
            speed at the line
        axes (matplotlib.axes.Axes, optional): Axes to plot on,
            if None new will be created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        title (optional): title of the plot
        color_species1 (optional): color of the speed of species 1 in the plot
        color_species2 (optional): color of the speed of species 2 in the plot
        color_total (optional): color of the total speed in the plot
        label_species1 (optional): tag of species 1 in the legend
        label_species2 (optional): tag of species 2 in the legend
        label_total (optional): tag of total speed in the legend
        line_width (optional): line width of the density timeseries
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis
        x_axis (optional): chose whether the 'frame' (default) or 'time' is plotted on the x-axis
        framerate (optional): give the framerate, when x-axis=='time'


    Returns:
         matplotlib.axes.Axes instance where the speeds are plotted
    """
    if axes is None:
        axes = plt.gca()

    color_sp1 = kwargs.get("color_species1", PEDPY_BLUE)
    color_sp2 = kwargs.get("color_species2", PEDPY_ORANGE)
    color_total = kwargs.get("color_total", PEDPY_GREEN)
    title = kwargs.get("title", "")
    x_axis = kwargs.get("x_axis", "frame")
    y_label = kwargs.get("y_label", "v / m/s")
    label_sp1 = kwargs.get("label_species1", "species 1")
    label_sp2 = kwargs.get("label_species2", "species 2")
    label_total = kwargs.get("label_total", "total")
    line_width = kwargs.get("line_width", 1.5)

    if x_axis == "time":
        x_label = kwargs.pop("x_label", "time / $s$")
        if TIME_COL in speed_at_line.columns:
            x = speed_at_line[TIME_COL]
        else:
            framerate = kwargs.pop("framerate", 1)
            if framerate == 1:
                title = "Attention: no framerate was available to calculate time from frame!"
                x = speed_at_line[FRAME_COL]
                x_label = "frame"
            else:
                x = speed_at_line[FRAME_COL] / framerate

    else:
        x_label = kwargs.pop("x_label", "frame")
        x = speed_at_line[FRAME_COL]

    return _plot_multiple_series(
        axes=axes,
        title=title,
        x=x,
        y_s=[
            speed_at_line[SPEED_SP1_COL],
            speed_at_line[SPEED_SP2_COL],
            speed_at_line[SPEED_COL],
        ],
        colors=[color_sp1, color_sp2, color_total],
        labels=[label_sp1, label_sp2, label_total],
        x_label=x_label,
        y_label=y_label,
        line_width=line_width,
    )


def plot_density_at_line(
    *,
    density_at_line: pd.DataFrame,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the density of both species and the total density at the line.

    Args:
        density_at_line(pd.DataFrame): DataFrame containing information on
            density at the line
        axes (matplotlib.axes.Axes, optional): Axes to plot on,
            if None new will be created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        title (optional): title of the plot
        color_species1 (optional): color of the density of species 1 in the plot
        color_species2 (optional): color of the density of species 2 in the plot
        color_total (optional): color of the total density in the plot
        label_species1 (optional): tag of species 1 in the legend
        label_species2 (optional): tag of species 2 in the legend
        label_total (optional): tag of total speed in the legend
        line_width (optional): line width of the density timeseries
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis
        x_axis (optional): chose whether the 'frame' (default) or 'time' is plotted on the x-axis
        framerate (optional): give the framerate, when x-axis=='time'

    Returns:
         matplotlib.axes.Axes instance where the densities are plotted
    """
    if axes is None:
        axes = plt.gca()

    color_sp1 = kwargs.get("color_species1", PEDPY_BLUE)
    color_sp2 = kwargs.get("color_species2", PEDPY_ORANGE)
    color_total = kwargs.get("color_total", PEDPY_GREEN)
    title = kwargs.get("title", "")
    x_axis = kwargs.pop("x_axis", "frame")
    y_label = kwargs.get("y_label", "$\\rho$ / 1/$m^2$")
    label_sp1 = kwargs.get("label_species1", "species 1")
    label_sp2 = kwargs.get("label_species2", "species 2")
    label_total = kwargs.get("label_total", "total")
    line_width = kwargs.get("line_width", 1.5)

    if x_axis == "time":
        x_label = kwargs.pop("x_label", "time / $s$")
        if TIME_COL in density_at_line.columns:
            x = density_at_line[TIME_COL]
        else:
            framerate = kwargs.pop("framerate", 1)
            if framerate == 1:
                title = "Attention: no framerate was available to calculate time from frame!"
                x = density_at_line[FRAME_COL]
                x_label = "frame"
            else:
                x = density_at_line[FRAME_COL] / framerate

    else:
        x_label = kwargs.pop("x_label", "frame")
        x = density_at_line[FRAME_COL]

    return _plot_multiple_series(
        axes=axes,
        title=title,
        x=x,
        y_s=[
            density_at_line[DENSITY_SP1_COL],
            density_at_line[DENSITY_SP2_COL],
            density_at_line[DENSITY_COL],
        ],
        colors=[color_sp1, color_sp2, color_total],
        labels=[label_sp1, label_sp2, label_total],
        x_label=x_label,
        y_label=y_label,
        line_width=line_width,
    )


def plot_flow_at_line(
    *,
    flow_at_line: pd.DataFrame,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the flow of both species and the total flow at the line.

    Args:
        flow_at_line(pd.DataFrame): DataFrame containing information on
            flow at the line
        axes (matplotlib.axes.Axes, optional): Axes to plot on,
            if None new will be created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        title (optional): title of the plot
        color_species1 (optional): color of the flow of species 1 in the plot
        color_species2 (optional): color of the flow of species 2 in the plot
        color_total (optional): color of the total flow in the plot
        label_species1 (optional): tag of species 1 in the legend
        label_species2 (optional): tag of species 2 in the legend
        label_total (optional): tag of total speed in the legend
        line_width (optional): line width of the density timeseries
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis
        x_axis (optional): chose whether the 'frame' (default) or 'time' is plotted on the x-axis
        framerate (optional): give the framerate, when x-axis=='time'

    Returns:
         matplotlib.axes.Axes instance where the profiles are plotted
    """
    if axes is None:
        axes = plt.gca()

    color_sp1 = kwargs.get("color_species1", PEDPY_BLUE)
    color_sp2 = kwargs.get("color_species2", PEDPY_ORANGE)
    color_total = kwargs.get("color_total", PEDPY_GREEN)
    title = kwargs.get("title", "")
    x_axis = kwargs.pop("x_axis", "frame")
    y_label = kwargs.get("y_label", "J / 1/s")
    label_sp1 = kwargs.get("lable_species1", "species 1")
    label_sp2 = kwargs.get("lable_species2", "species 2")
    label_total = kwargs.get("lable_total", "total")
    line_width = kwargs.get("line_width", 1.5)

    if x_axis == "time":
        x_label = kwargs.pop("x_label", "time / $s$")
        if TIME_COL in flow_at_line.columns:
            x = flow_at_line[TIME_COL]
        else:
            framerate = kwargs.pop("framerate", 1)
            if framerate == 1:
                title = "Attention: no framerate was available to calculate time from frame!"
                x = flow_at_line[FRAME_COL]
                x_label = "frame"
            else:
                x = flow_at_line[FRAME_COL] / framerate

    else:
        x_label = kwargs.pop("x_label", "frame")
        x = flow_at_line[FRAME_COL]

    return _plot_multiple_series(
        axes=axes,
        title=title,
        x=x,
        y_s=[
            flow_at_line[FLOW_SP1_COL],
            flow_at_line[FLOW_SP2_COL],
            flow_at_line[FLOW_COL],
        ],
        colors=[color_sp1, color_sp2, color_total],
        labels=[label_sp1, label_sp2, label_total],
        x_label=x_label,
        y_label=y_label,
        line_width=line_width,
    )


def plot_nt(
    *,
    nt: pd.DataFrame,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the number of pedestrians crossing a line over time.

    Args:
        nt (pd.DataFrame): cumulative number of pedestrians over time
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will be
            created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        color (optional): color of the plot
        title (optional): title of the plot
        line_width (optional): line width of the N-t diagram
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis

    Returns:
        matplotlib.axes.Axes instance where the number of pedestrians is plotted
    """
    if axes is None:
        axes = plt.gca()

    color = kwargs.pop("color", PEDPY_BLUE)
    title = kwargs.pop("title", "")
    line_width = kwargs.pop("line_width", 1.5)
    x_label = kwargs.pop("x_label", "t / s")
    y_label = kwargs.pop("y_label", "cumulative pedestrians")
    return _plot_series(
        axes=axes,
        title=title,
        x=nt[TIME_COL],
        y=nt[CUMULATED_COL],
        color=color,
        line_width=line_width,
        x_label=x_label,
        y_label=y_label,
        **kwargs,
    )


def plot_density(
    *,
    density: pd.DataFrame,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the density over time.

    Args:
        density(pd.DataFrame) : density per frame
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will be
            created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        color (optional): color of the plot
        title (optional): title of the plot
        x_axis (optional): chose whether the 'frame' (default) or 'time' is plotted on the x-axis
        framerate (optional): give the framerate, when x-axis=='time'
        line_width (optional): line width of the density timeseries
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis

    Returns:
        matplotlib.axes.Axes instance where the density is plotted
    """
    if axes is None:
        axes = plt.gca()

    color = kwargs.pop("color", PEDPY_BLUE)
    line_width = kwargs.pop("line_width", 1.5)
    title = kwargs.pop("title", "")
    x_axis = kwargs.pop("x_axis", "frame")
    y_label = kwargs.pop("y_label", "$\\rho$ / 1/$m^2$")

    if x_axis == "time":
        x_label = kwargs.pop("x_label", "time / $s$")
        if TIME_COL in density.columns:
            x = density[TIME_COL]
        else:
            framerate = kwargs.pop("framerate", 1)
            if framerate == 1:
                title = "Attention: no framerate was available to calculate time from frame!"
                x = density[FRAME_COL]
                x_label = "frame"
            else:
                x = density[FRAME_COL] / framerate

    else:
        x_label = kwargs.pop("x_label", "frame")
        x = density[FRAME_COL]

    return _plot_series(
        axes=axes,
        title=title,
        x=x,
        y=density[DENSITY_COL],
        color=color,
        line_width=line_width,
        x_label=x_label,
        y_label=y_label,
        **kwargs,
    )


def plot_speed(
    *,
    speed: pd.DataFrame,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the speed over time.

    Args:
        speed(pd.Series): speed per frame
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will be
            created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        color (optional): color of the plot
        line_width (optional): line width of the speed timeseries
        title (optional): title of the plot
        x_axis (optional): chose whether the 'frame' (default) or 'time' is plotted on the x-axis
        framerate (optional): give the framerate, when x-axis=='time'
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis

    Returns:
        matplotlib.axes.Axes instance where the density is plotted
    """
    if axes is None:
        axes = plt.gca()

    color = kwargs.pop("color", PEDPY_BLUE)
    line_width = kwargs.pop("line_width", 1.5)
    title = kwargs.pop("title", "")
    x_axis = kwargs.pop("x_axis", "frame")
    y_label = kwargs.pop("y_label", "v / m/s")

    if x_axis == "time":
        x_label = kwargs.pop("x_label", "time / $s$")
        if TIME_COL in speed.columns:
            x = speed[TIME_COL]
        else:
            framerate = kwargs.pop("framerate", 1)
            if framerate == 1:
                title = "Attention: no framerate was available to calculate time from frame!"
                x = speed[FRAME_COL]
                x_label = "frame"
            else:
                x = speed[FRAME_COL] / framerate

    else:
        x_label = kwargs.pop("x_label", "frame")
        x = speed[FRAME_COL]

    return _plot_series(
        axes=axes,
        title=title,
        x=x,
        y=speed[SPEED_COL],
        color=color,
        line_width=line_width,
        x_label=x_label,
        y_label=y_label,
        **kwargs,
    )


def _plot_violin_xy(
    *,
    data: pd.Series,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    if axes is None:
        axes = plt.gca()

    facecolor = kwargs.pop("facecolor", PEDPY_BLUE)
    edgecolor = kwargs.pop("edgecolor", PEDPY_RED)
    title = kwargs.pop("title", "")
    x_label = kwargs.pop("x_label", "")
    y_label = kwargs.pop("y_label", "")

    axes.set_title(title)
    violin_parts = axes.violinplot(
        data,
        showmeans=True,
        showextrema=True,
        showmedians=True,
        **kwargs,
    )
    for parts in violin_parts["bodies"]:  # type: ignore[attr-defined]
        parts.set_facecolor(facecolor)
        parts.set_edgecolor(edgecolor)

    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    axes.set_xticks([])
    return axes


def plot_speed_distribution(
    *,
    speed: pd.DataFrame,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the speed distribution as violin plot.

    Args:
        speed(pd.DataFrame): speed of the pedestrians
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will be
            created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        facecolor (optional): color of the plot body
        edgecolor (optional): color of the edges of the plot
        title (optional): title of the plot
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis


    Returns:
        matplotlib.axes.Axes instance where the density is plotted
    """
    if "title" not in kwargs:
        kwargs["title"] = "Individual speed"
    if "y_label" not in kwargs:
        kwargs["y_label"] = "m/s"
    return _plot_violin_xy(data=speed.speed, axes=axes, **kwargs)


def plot_density_distribution(
    *,
    density: pd.DataFrame,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the density distribution as violin plot.

    Args:
        density(pd.DataFrame): individual density of the pedestrian
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will be
            created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        facecolor (optional): color of the plot body
        edgecolor (optional): color of the edges of the plot
        title (optional): title of the plot
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis


    Returns:
        matplotlib.axes.Axes instance where the density is plotted
    """
    if "title" not in kwargs:
        kwargs["title"] = "Individual density"
    if "y_label" not in kwargs:
        kwargs["y_label"] = "$\\rho$ / 1/$m^2$"
    return _plot_violin_xy(data=density.density, axes=axes, **kwargs)


def plot_crossing_speed_flow(
    *,
    flow: pd.DataFrame,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the relationship of mean speed and flow while crossing a measurement line.

    Args:
        flow(pd.DataFrame): flow for some given crossing_frames and nt
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will be
            created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        color (optional): color of the plot
        title (optional): title of the plot
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis
        marker (optional): Markerstyle
        marker_size (optional): Size of the markers

    Returns:
        matplotlib.axes.Axes instance where the flow is plotted
    """
    if axes is None:
        axes = plt.gca()

    color = kwargs.pop("color", PEDPY_BLUE)
    title = kwargs.pop("title", "")
    x_label = kwargs.pop("x_label", "J / 1/s")
    y_label = kwargs.pop("y_label", "v / m/s")
    marker = kwargs.get("marker", "o")
    marker_size = kwargs.get("marker_size", 16)
    axes.set_title(title)
    axes.scatter(
        flow[FLOW_COL],
        flow[MEAN_SPEED_COL],
        color=color,
        s=marker_size,
        marker=marker,
        **kwargs,
    )
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    return axes


def plot_acceleration(
    *,
    acceleration: pd.DataFrame,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the acceleration over time.

    Args:
        acceleration(pd.Series): acceleration per frame
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will be
            created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        color (optional): color of the plot
        line_width (optional): line width of the acceleration time series
        title (optional): title of the plot
        x_axis (optional): chose whether the 'frame' (default) or 'time' is plotted on the x-axis
        framerate (optional): give the framerate, when x-axis=='time'
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis

    Returns:
        matplotlib.axes.Axes instance where the density is plotted
    """
    if axes is None:
        axes = plt.gca()

    color = kwargs.pop("color", PEDPY_BLUE)
    line_width = kwargs.pop("line_width", 1.5)
    title = kwargs.pop("title", "")
    x_axis = kwargs.pop("x_axis", "frame")
    y_label = kwargs.pop("y_label", "a / $m/s^2$")

    if x_axis == "time":
        x_label = kwargs.pop("x_label", "time / $s$")
        if TIME_COL in acceleration.columns:
            x = acceleration[TIME_COL]
        else:
            framerate = kwargs.pop("framerate", 1)
            if framerate == 1:
                title = "Attention: no framerate was available to calculate time from frame!"
                x = acceleration[FRAME_COL]
                x_label = "frame"
            else:
                x = acceleration[FRAME_COL] / framerate

    else:
        x_label = kwargs.pop("x_label", "frame")
        x = acceleration[FRAME_COL]

    return _plot_series(
        axes=axes,
        title=title,
        x=x,
        y=acceleration[ACC_COL],
        color=color,
        line_width=line_width,
        x_label=x_label,
        y_label=y_label,
        **kwargs,
    )


def plot_neighborhood(
    *,
    pedestrian_id: int,
    neighbors: pd.DataFrame,
    frame: int,
    voronoi_data: pd.DataFrame,
    walkable_area: Optional[WalkableArea] = None,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plots the neighborhood of a specified pedestrian.

    This function visualizes the neighborhood for a given pedestrian at a
    specified frame using Voronoi polygons for each pedestrian. It colors
    the specified pedestrian, their neighbors, and other pedestrians
    distinctly based on the neighborhood data.

    Args:
        pedestrian_id(int): id of pedestrian to plot neighbors for
        neighbors(pd.DataFrame): neighborhood data based on the Voronoi cells
        frame(int): frame for which the plot is created
        voronoi_data (pd.DataFrame): individual Voronoi polygon for each person
            and frame
        walkable_area(WalkableArea): WalkableArea object of plot
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will be
            created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        base_color (optional): color of the base pedestrian, whose neighborhood
            will be highlighted
        base_alpha (optional): alpha of the base pedestrian
        neighbor_color (optional): color of neighbor pedestrians of the base
            pedestrian
        neighbor_alpha (optional): alpha of the neighbor pedestrians
        default_color (optional): color of default pedestrians, which are not
            neighbors of the base pedestrian
        default_alpha (optional): alpha of the default pedestrians
        border_line_color (optional): color of the borders
        border_line_width (optional): line width of the borders
        hole_color (optional): background color of holes
        hole_alpha (optional): alpha of background color for holes
        title (optional): title of the plot
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis


    Returns:
        matplotlib.axes.Axes: instances where the neighborhood is plotted
    """
    if NEIGHBORS_COL in neighbors.columns:
        # Extract neighbors from when they are stored as list in a column
        neighbors_in_frame = neighbors[neighbors[FRAME_COL] == frame].set_index(ID_COL)
        neighbor_ids = neighbors_in_frame[NEIGHBORS_COL].to_dict()
    elif NEIGHBOR_ID_COL in neighbors.columns:
        # Extract neighbors from when they are stored as one neighbor per row
        neighbors_in_frame = neighbors[neighbors[FRAME_COL] == frame]
        neighbor_ids = neighbors_in_frame.groupby(ID_COL)[NEIGHBOR_ID_COL].apply(set).to_dict()
    else:
        raise PedPyRuntimeError("Unknown neighbor data format")

    return _plot_neighborhood(
        pedestrian_id=pedestrian_id,
        neighbor_ids=neighbor_ids,
        frame=frame,
        voronoi_data=voronoi_data,
        walkable_area=walkable_area,
        axes=axes,
        **kwargs,
    )


def _plot_neighborhood(
    *,
    pedestrian_id: int,
    neighbor_ids: dict[int, List[int]],
    frame: int,
    voronoi_data: pd.DataFrame,
    walkable_area: Optional[WalkableArea] = None,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the neighborhood of a pedestrian.

    Args:
        pedestrian_id(int): id of pedestrian to plot neighbors for
        neighbor_ids(dict[int, List[int]]): neighborhood with base id as key
        frame(int): frame for which the plot is created
        voronoi_data (pd.DataFrame): individual Voronoi polygon for each person
            and frame
        walkable_area(WalkableArea): WalkableArea object of plot
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will be
            created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        base_color (optional): color of the base pedestrian, whose neighborhood
            will be highlighted
        base_alpha (optional): alpha of the base pedestrian
        neighbor_color (optional): color of neighbor pedestrians of the base
            pedestrian
        neighbor_alpha (optional): alpha of the neighbor pedestrians
        default_color (optional): color of default pedestrians, which are not
            neighbors of the base pedestrian
        default_alpha (optional): alpha of the default pedestrians
        border_line_color (optional): color of the borders
        border_line_width (optional): line width of the borders
        hole_color (optional): background color of holes
        hole_alpha (optional): alpha of background color for holes
        title (optional): title of the plot
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis

    Returns:
        matplotlib.axes.Axes: instances where the neighborhood is plotted
    """
    # Extract color settings from kwargs
    base_color = to_rgb(kwargs.pop("base_color", PEDPY_RED))
    base_alpha = kwargs.pop("base_alpha", 0.5)
    neighbor_color = to_rgb(kwargs.pop("neighbor_color", PEDPY_GREEN))
    neighbor_alpha = kwargs.pop("neighbor_alpha", 0.5)
    default_color = to_rgb(kwargs.pop("default_color", PEDPY_GREY))
    default_alpha = kwargs.pop("default_alpha", 0.2)

    x_label = kwargs.pop("x_label", r"x / m")
    y_label = kwargs.pop("y_label", r"y / m")

    # Filter voronoi_data for polygons in the same frame
    voronoi_neighbors = voronoi_data[voronoi_data[FRAME_COL] == frame]

    # Prepare arrays for colors and alphas to avoid conditionals in the loop
    ped_ids = voronoi_neighbors[ID_COL].to_numpy()
    polygons = voronoi_neighbors[POLYGON_COL].to_numpy()
    colors = np.full((len(ped_ids), 3), default_color, dtype=float)
    alphas = np.full(len(ped_ids), default_alpha)

    # Set base pedestrian color and neighbors colors
    for idx, ped_id in enumerate(ped_ids):
        if ped_id == pedestrian_id:
            colors[idx] = base_color
            alphas[idx] = base_alpha
        elif ped_id in neighbor_ids.get(pedestrian_id, []):
            colors[idx] = neighbor_color
            alphas[idx] = neighbor_alpha

    # Set up the plot
    if axes is None:
        axes = plt.gca()

    # Plot the walkable area
    if walkable_area is not None:
        axes = plot_walkable_area(axes=axes, walkable_area=walkable_area, **kwargs)
    else:
        x_min, y_min, x_max, y_max = shapely.MultiPolygon(polygons).bounds
        margin_x = 0.05 * (x_max - x_min)
        margin_y = 0.05 * (y_max - y_min)
        axes.set_xlim(x_min - margin_x, x_max + margin_x)
        axes.set_ylim(y_min - margin_y, y_max + margin_y)

    # Create boolean masks for each type of polygon
    default_mask = np.all(colors == default_color, axis=1)
    neighbor_mask = np.all(colors == neighbor_color, axis=1)
    base_mask = np.all(colors == base_color, axis=1)

    # Plot polygons in order: default -> neighbors -> base
    for mask, color, alpha in [
        (default_mask, default_color, default_alpha),
        (neighbor_mask, neighbor_color, neighbor_alpha),
        (base_mask, base_color, base_alpha),
    ]:
        for poly in polygons[mask]:
            _plot_polygon(
                axes=axes,
                polygon=poly,
                line_color=color,
                polygon_color=color,
                polygon_alpha=alpha,
            )

    # Set aspect ratio
    axes.set_aspect("equal")

    title = kwargs.pop("title", "Neighbors of pedestrian {}".format(pedestrian_id))
    axes.set_title(title)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)

    return axes


def plot_time_distance(  # noqa: PLR0915
    *,
    time_distance: pd.DataFrame,
    speed: Optional[pd.DataFrame] = None,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plots the time to reach a target over distance.

    If a speed DataFrame is provided,
    lines will be colored according to speed values.

    Args:
        time_distance (pd.DataFrame): DataFrame containing information on time
            and distance to some target
        speed (pd.DataFrame, optional): DataFrame containing speed calculation.
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will be
            created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        marker_color (optional): color of the markers on the plot
        marker_size (optional): size of the markers
        marker (optional): type of the markers
        line_color (optional): color of the lines on the plot
        line_width (optional): width of the line sof the plot
        line_alpha (optional): alpha value of the plotted lines
        title (optional): title of the plot
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis

    Returns:
        matplotlib.axes.Axes instance where the distance is plotted
    """

    def _setup_plot(axes: matplotlib.axes.Axes, **kwargs: Any) -> None:
        """Configures the initial settings of the plot, incl. title and labels.

        Args:
        axes: The matplotlib axes to configure.
        **kwargs: Keyword arguments containing
        'title', 'x_label' and 'y_label'.
        """
        title = kwargs.get("title", "")
        x_label = kwargs.get("x_label", "Distance / m")
        y_label = kwargs.get("y_label", "Time / s")

        axes.set_title(title)
        axes.set_xlabel(x_label)
        axes.set_ylabel(y_label)

    def _scatter_min_data(
        axes: matplotlib.axes.Axes,
        ped_data: pd.DataFrame,
        color: str,
        marker_size: float,
        marker: str,
    ) -> None:
        """Adds a scatter plot marker at the start of a pedestrian's line.

        Args:
        axes: The matplotlib axes to plot on.
        ped_data: DataFrame containing pedestrian data.
        color: Color of the scatter plot marker.
        marker_size: Size of the markers.
        marker: Type of marker.
        """
        min_data = ped_data.loc[ped_data.groupby(ID_COL)[FRAME_COL].idxmin()]
        axes.scatter(
            min_data.distance,
            min_data.time,
            color=color,
            s=marker_size,
            marker=marker,
        )

    def _scatter_min_data_with_color(
        axes: matplotlib.axes.Axes,
        ped_data: pd.DataFrame,
        norm: Normalize,
        marker_size: float,
        marker: str,
    ) -> None:
        """Adds a scatter plot marker at the start of a pedestrian's line.

        Args:
        axes: The matplotlib axes to plot on.
        ped_data: DataFrame containing pedestrian data.
        norm: Normalization for the colormap based on speed.
        cmap: The colormap to use for coloring the line based on speed.
        frame_rate: Frame rate used to adjust time values.
        color: Color of the scatter plot marker.
        marker_size: Size of the markers.
        marker: Type of marker.
        """
        min_data = ped_data.loc[ped_data.groupby(ID_COL)[FRAME_COL].idxmin()]
        axes.scatter(
            min_data.distance,
            min_data.time,
            c=min_data.speed,
            cmap="jet",
            norm=norm,
            s=marker_size,
            marker=marker,
        )

    def _plot_line(
        axes: matplotlib.axes.Axes,
        ped_data: pd.DataFrame,
        color: str,
        line_width: float,
        line_alpha: float,
    ) -> None:
        """Plots a line for a single pedestrian's data.

        Args:
        axes: The matplotlib axes to plot on.
        ped_data: DataFrame containing a single pedestrian's distance and time
            data.
        color: Color of the line.
        line_width: Width of the line.
        line_alpha: Alpha of the lines.
        """
        axes.plot(
            ped_data.distance,
            ped_data.time,
            color=color,
            alpha=line_alpha,
            lw=line_width,
        )

    def _plot_colored_line(
        axes: matplotlib.axes.Axes,
        ped_data: pd.DataFrame,
        norm: Normalize,
        line_width: float,
        line_alpha: float,
    ) -> None:
        """Plots a line for a single pedestrian's data.

        The color of the line segment indicated the pedestrian speed at
        this time.

        Args:
        axes: The matplotlib axes to plot on.
        ped_data: DataFrame containing a single pedestrian's distance and time
            data.
        norm: Normalization for the colormap based on speed.
        cmap: The colormap to use for coloring the line based on speed.
        line_width: Width of the lines.
        line_alpha: Alpha of the lines.
        """
        points = ped_data[["distance", "time"]].to_numpy()
        speed_id = ped_data.speed.to_numpy()
        segments = [
            [
                (points[i, 0], points[i, 1]),
                (points[i + 1, 0], points[i + 1, 1]),
            ]
            for i in range(len(points) - 1)
        ]
        line_collection = LineCollection(segments, cmap="jet", alpha=line_alpha, norm=norm)
        line_collection.set_array(speed_id)
        line_collection.set_linewidth(line_width)
        axes.add_collection(line_collection)

    def _add_colorbar(axes: matplotlib.axes.Axes, norm: Normalize) -> None:
        """Adds a colorbar to the plot, mapping the speed values to colors.

        Args:
        axes: The matplotlib axes to plot on.
        cmap: The colormap used for the plot.
        norm: Normalization used for the colormap.
        """
        scalar_map = plt.cm.ScalarMappable(cmap="jet", norm=norm)
        scalar_map.set_array([])
        cbar = plt.colorbar(scalar_map, ax=axes)
        cbar.set_label("Speed / m/s")

    def _finalize_plot(axes: matplotlib.axes.Axes) -> None:
        """Applies final adjustments to the plot.

        These final adjustments include autoscaling and setting margins.

        Args:
        axes: The matplotlib axes to adjust.
        """
        axes.autoscale()
        axes.margins(0.1)
        axes.grid(alpha=0.3)
        axes.set_xlim(0, None)
        axes.set_ylim(0, None)

    def _plot_with_speed_colors(
        axes: matplotlib.axes.Axes,
        time_distance: pd.DataFrame,
        speed: pd.DataFrame,
        **kwargs: Any,
    ) -> None:
        """Plots pedestrian data with lines colored according to speed.

        Args:
        axes: The matplotlib axes to plot on.
        time_distance: DataFrame containing the pedestrian data.
        speed: DataFrame containing speed calculations.
        frame_rate: Frame rate used to adjust time values.
        **kwargs: Additional customization options (line_width, line_alpha, marker_size, marker).
        """
        line_width = kwargs.pop("line_width", 0.5)
        line_alpha = kwargs.pop("line_alpha", 0.7)
        marker_size = kwargs.pop("marker_size", 5)
        marker = kwargs.pop("marker", "o")
        time_distance = time_distance.merge(speed, on=[ID_COL, FRAME_COL])
        norm = Normalize(vmin=time_distance.speed.min(), vmax=time_distance.speed.max())

        for _, ped_data in time_distance.groupby(ID_COL):
            _plot_colored_line(axes, ped_data, norm, line_width, line_alpha)

        _scatter_min_data_with_color(axes, time_distance, norm, marker_size, marker)
        _add_colorbar(axes, norm)

    def _plot_without_colors(
        axes: matplotlib.axes.Axes,
        time_distance: pd.DataFrame,
        **kwargs: Any,
    ) -> None:
        """Plots pedestrian data without using speed colors.

        Args:
        axes: The matplotlib axes to plot on.
        time_distance: DataFrame containing the pedestrian data.
        frame_rate: Frame rate used to adjust time values.
        **kwargs: Additional customization options (line_color, line_width, marker_color, marker_size, marker).
        """
        line_color = kwargs.pop("line_color", PEDPY_GREY)
        line_width = kwargs.pop("line_width", 0.5)
        line_alpha = kwargs.pop("line_alpha", 0.7)
        marker_color = kwargs.pop("marker_color", PEDPY_GREY)
        marker_size = kwargs.pop("marker_size", 5)
        marker = kwargs.pop("marker", "o")
        for _, ped_data in time_distance.groupby(ID_COL):
            _plot_line(axes, ped_data, line_color, line_width, line_alpha)

        _scatter_min_data(axes, time_distance, marker_color, marker_size, marker)

    axes = axes or plt.gca()
    _setup_plot(axes, **kwargs)
    if speed is not None:
        _plot_with_speed_colors(axes, time_distance, speed, **kwargs)
    else:
        _plot_without_colors(axes, time_distance, **kwargs)

    _finalize_plot(axes)

    return axes


def plot_profiles(
    *,
    walkable_area: WalkableArea,
    measurement_area: Optional[AxisAlignedMeasurementArea] = None,
    profiles: list[NDArray[np.float64]],
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the mean of the profiles.

    Args:
        walkable_area(WalkableArea): walkable area of the plot
        measurement_area (MeasurementArea): Measurement area for which the
            profiles are computed.

        profiles(list): List of profiles like speed or density profiles
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will be
            created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        title (optional): title of the plot
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis
        walkable_color (optional): color of the walkable area in the plot
        hole_color (optional): background color of holes
        hole_alpha (optional): alpha of background color for holes

    Returns:
         matplotlib.axes.Axes instance where the profiles are plotted
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_profiles = np.nanmean(profiles, axis=0)

    bounds = walkable_area.bounds

    if measurement_area is not None:
        bounds = measurement_area.bounds

    title = kwargs.pop("title", "")
    walkable_color = kwargs.pop("walkable_color", "w")
    hole_color = kwargs.pop("hole_color", "w")
    hole_alpha = kwargs.pop("hole_alpha", 1.0)
    vmin = kwargs.pop("vmin", np.nanmin(mean_profiles))
    vmax = kwargs.pop("vmax", np.nanmax(mean_profiles))
    label = kwargs.pop("label", None)

    if axes is None:
        axes = plt.gca()

    imshow = axes.imshow(
        mean_profiles,
        extent=(bounds[0], bounds[2], bounds[1], bounds[3]),
        cmap=kwargs.pop("cmap", "jet"),
        vmin=vmin,
        vmax=vmax,
        **kwargs,
    )
    divider = make_axes_locatable(axes)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    fig = plt.gcf()

    fig.colorbar(imshow, cax=cax, orientation="vertical", label=label)

    axes.plot(*walkable_area.polygon.exterior.xy, color=walkable_color)
    plot_walkable_area(
        walkable_area=walkable_area,
        axes=axes,
        hole_color=hole_color,
        hole_alpha=hole_alpha,
    )

    axes.set_title(title)

    return axes


def plot_rset_map(
    *,
    walkable_area: WalkableArea,
    rset_map: NDArray[np.float64],
    measurement_area: Optional[AxisAlignedMeasurementArea] = None,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot an RSET (Required Safe Egress Time) map.

    Args:
        walkable_area(WalkableArea): walkable area of the plot
        rset_map: 2-D array as returned by
            :func:`~profile_calculator.compute_rset_map`
        measurement_area (AxisAlignedMeasurementArea): measurement area
            used when computing the RSET map (optional)
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will
            be created
        kwargs: Additional parameters to change the plot appearance

    Keyword Args:
        title (optional): title of the plot
        cmap (optional): colormap (default ``"jet"``)
        vmin (optional): minimum value for the colormap
        vmax (optional): maximum value for the colormap
        label (optional): colorbar label (default ``"time / s"``)
        font_size (optional): font size for axis and colorbar labels
            (default 14)
        title_size (optional): font size for the title (default 16)
        tick_size (optional): font size for tick labels (default 12)
        walkable_color (optional): color of the walkable area border
        hole_color (optional): background color of holes
        hole_alpha (optional): alpha of background color for holes

    Returns:
         matplotlib.axes.Axes instance where the RSET map is plotted
    """
    bounds = walkable_area.bounds

    if measurement_area is not None:
        bounds = measurement_area.bounds

    title = kwargs.pop("title", "RSET map")
    walkable_color = kwargs.pop("walkable_color", "w")
    hole_color = kwargs.pop("hole_color", "w")
    hole_alpha = kwargs.pop("hole_alpha", 1.0)
    vmin = kwargs.pop("vmin", np.nanmin(rset_map))
    vmax = kwargs.pop("vmax", np.nanmax(rset_map))
    label = kwargs.pop("label", "time / s")

    font_size = kwargs.pop("font_size", 14)
    title_size = kwargs.pop("title_size", 16)
    tick_size = kwargs.pop("tick_size", 12)

    if axes is None:
        axes = plt.gca()

    axes.set_title(title, fontsize=title_size)
    axes.set_xlabel("x / m", fontsize=font_size)
    axes.set_ylabel("y / m", fontsize=font_size)
    axes.tick_params(labelsize=tick_size)
    imshow = axes.imshow(
        rset_map,
        extent=(bounds[0], bounds[2], bounds[1], bounds[3]),
        cmap=kwargs.pop("cmap", "jet"),
        vmin=vmin,
        vmax=vmax,
        **kwargs,
    )
    divider = make_axes_locatable(axes)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    fig = plt.gcf()

    cb = fig.colorbar(imshow, cax=cax, orientation="vertical", label=label)
    cb.ax.tick_params(labelsize=tick_size)
    cb.set_label(label, fontsize=font_size)

    axes.plot(*walkable_area.polygon.exterior.xy, color=walkable_color)
    plot_walkable_area(
        walkable_area=walkable_area,
        axes=axes,
        hole_color=hole_color,
        hole_alpha=hole_alpha,
        title=title,
        x_label=axes.get_xlabel(),
        y_label=axes.get_ylabel(),
    )

    return axes


def plot_walkable_area(
    *,
    walkable_area: WalkableArea,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the given walkable area in 2-D.

    Args:
        walkable_area (WalkableArea): WalkableArea object to plot
        axes (matplotlib.axes.Axes): Axes to plot on, if None new will be
            created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        border_line_color (optional): color of the lines of the borders
        border_line_width (optional): line width of the borders
        hole_color (optional): background color of holes
        hole_alpha (optional): alpha of background color for holes
        title (optional): title of the plot
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis


    Returns:
        matplotlib.axes.Axes instance where the walkable area is plotted
    """
    if axes is None:
        axes = plt.gca()

    border_line_color = kwargs.pop("border_line_color", PEDPY_GREY)
    border_line_width = kwargs.pop("border_line_width", 1.0)

    hole_color = kwargs.pop("hole_color", "lightgrey")
    hole_alpha = kwargs.pop("hole_alpha", 1.0)

    title = kwargs.pop("title", "")
    x_label = kwargs.pop("x_label", r"x / m")
    y_label = kwargs.pop("y_label", r"y / m")

    axes = _plot_polygon(
        polygon=walkable_area.polygon,
        polygon_color="none",
        line_color=border_line_color,
        line_width=border_line_width,
        hole_color=hole_color,
        hole_alpha=hole_alpha,
        axes=axes,
    )

    axes.set_title(title)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)

    axes.autoscale_view()

    return axes


def plot_trajectories(
    *,
    traj: TrajectoryData,
    walkable_area: Optional[WalkableArea] = None,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the given trajectory and walkable area in 2-D.

    Args:
        traj (TrajectoryData): Trajectory object to plot
        walkable_area (WalkableArea, optional): WalkableArea object to plot
        axes (matplotlib.axes.Axes, optional): Axes to plot on,
            if None new will be created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        traj_color (optional): color of the trajectories
        traj_width (optional): width of the trajectories
        traj_alpha (optional): alpha of the trajectories
        traj_start_marker (optional): marker to indicate the start of the
            trajectory
        traj_start_color (optional): color of the start marker, defaults to
            traj_color if not set
        traj_start_marker_alpha (optional): alpha of the start marker,
            defaults to 1.0
        traj_end_marker (optional): marker to indicate the end of the trajectory
        traj_end_color (optional): color of the end marker, defaults to
            traj_color if not set
        traj_end_marker_alpha (optional): alpha of the end marker,
            defaults to 1.0
        traj_start_marker_size (optional): size of the start marker, defaults
            to None if not set (markers will be sized automatically by matplotlib)
        traj_end_marker_size (optional): size of the end marker, defaults to
            None if not set
        traj_frame (optional): frame number at which to plot a position
            marker for each pedestrian
        traj_frame_marker (optional): marker style for the frame position
            markers
        traj_frame_color (optional): color of the frame position markers,
            defaults to traj_color if not set
        traj_frame_marker_size (optional): size of the frame position markers,
            defaults to None if not set (markers will be sized automatically by matplotlib)
        traj_frame_marker_alpha (optional): alpha of the frame position
            markers, defaults to 1.0
        border_line_color (optional): color of the borders
        border_line_width (optional): line width of the borders
        hole_color (optional): background color of holes
        hole_alpha (optional): alpha of background color for holes
        title (optional): title of the plot
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis

    Returns:
        matplotlib.axes.Axes instance where the trajectories are plotted
    """
    traj_color = kwargs.pop("traj_color", PEDPY_RED)
    traj_width = kwargs.pop("traj_width", 1.0)
    traj_alpha = kwargs.pop("traj_alpha", 1.0)

    traj_start_marker = kwargs.pop("traj_start_marker", "")
    traj_start_color = kwargs.pop("traj_start_color", traj_color)
    traj_start_marker_alpha = kwargs.pop("traj_start_marker_alpha", 1.0)
    traj_end_marker = kwargs.pop("traj_end_marker", "")
    traj_end_color = kwargs.pop("traj_end_color", traj_color)
    traj_end_marker_alpha = kwargs.pop("traj_end_marker_alpha", 1.0)
    traj_start_marker_size = kwargs.pop("traj_start_marker_size", None)
    traj_end_marker_size = kwargs.pop("traj_end_marker_size", None)
    traj_frame = kwargs.pop("traj_frame", None)
    traj_frame_marker = kwargs.pop("traj_frame_marker", "o")
    traj_frame_color = kwargs.pop("traj_frame_color", traj_color)
    traj_frame_marker_size = kwargs.pop("traj_frame_marker_size", None)
    traj_frame_marker_alpha = kwargs.pop("traj_frame_marker_alpha", 1.0)

    title = kwargs.pop("title", "")
    x_label = kwargs.pop("x_label", r"x / m")
    y_label = kwargs.pop("y_label", r"y / m")

    if axes is None:
        axes = plt.gca()

    if walkable_area is not None:
        axes = plot_walkable_area(walkable_area=walkable_area, axes=axes, **kwargs)

    for _, ped in traj.data.groupby(ID_COL):
        axes.plot(
            ped[X_COL],
            ped[Y_COL],
            alpha=traj_alpha,
            color=traj_color,
            linewidth=traj_width,
            zorder=2,
        )
        axes.scatter(
            ped[ped[FRAME_COL] == ped[FRAME_COL].min()][X_COL],
            ped[ped[FRAME_COL] == ped[FRAME_COL].min()][Y_COL],
            color=traj_start_color,
            marker=traj_start_marker,
            s=traj_start_marker_size,
            alpha=traj_start_marker_alpha,
            zorder=3,
        )
        axes.scatter(
            ped[ped[FRAME_COL] == ped[FRAME_COL].max()][X_COL],
            ped[ped[FRAME_COL] == ped[FRAME_COL].max()][Y_COL],
            color=traj_end_color,
            marker=traj_end_marker,
            s=traj_end_marker_size,
            alpha=traj_end_marker_alpha,
            zorder=3,
        )
        if traj_frame is not None:
            frame_data = ped[ped[FRAME_COL] == traj_frame]
            if not frame_data.empty:
                axes.scatter(
                    frame_data[X_COL],
                    frame_data[Y_COL],
                    color=traj_frame_color,
                    marker=traj_frame_marker,
                    s=traj_frame_marker_size,
                    alpha=traj_frame_marker_alpha,
                    zorder=3,
                )

    axes.set_title(title)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)

    return axes


def _slice_by_frame(frame_arr: NDArray[Any]) -> tuple[NDArray[Any], dict[int, tuple[int, int]]]:
    """Get the unique frames and the range of rows of each frame in the frame-sorted data."""
    unique_frames, starts = np.unique(frame_arr, return_index=True)
    ends = np.append(starts[1:], len(frame_arr))
    return unique_frames, dict(
        zip(unique_frames.tolist(), zip(starts.tolist(), ends.tolist(), strict=True), strict=True)
    )


def _setup_animation_axes(
    axes: matplotlib.axes.Axes,
    *,
    bounds: tuple[float, float, float, float],
    x_label: str,
    y_label: str,
) -> None:
    """Fix the axis limits for the whole animation, so they don't shift per frame."""
    x_min, y_min, x_max, y_max = bounds
    margin_x = 0.05 * (x_max - x_min) or 0.5
    margin_y = 0.05 * (y_max - y_min) or 0.5
    axes.set_xlim(x_min - margin_x, x_max + margin_x)
    axes.set_ylim(y_min - margin_y, y_max + margin_y)
    axes.set_aspect("equal")
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)


def _animation_colorbar_axes(axes: matplotlib.axes.Axes) -> matplotlib.axes.Axes:
    """Axes for a colorbar as high as the plot, with a fixed width so wide and tall layouts look alike."""
    return make_axes_locatable(axes).append_axes("right", size=0.15, pad=0.1)


def _animation_frame_title(title: str, frame: int, frame_rate: float) -> str:
    """Title of an animation frame, with the time if the frame rate is known."""
    time_str = f"  t = {frame / frame_rate:.2f} s" if frame_rate > 0 else ""
    frame_str = f"Frame: {frame}{time_str}"
    return f"{title}  –  {frame_str}" if title else frame_str  # noqa: RUF001


def _animation_interval(frame_rate: float, frame_step: int, realtime_factor: float) -> float:
    """Delay between the animated frames in ms, 50 ms at factor 1 if the frame rate is unknown."""
    if frame_rate > 0:
        return 1000 * frame_step / (frame_rate * realtime_factor)
    return 50 / realtime_factor


def animate_trajectories(  # noqa: PLR0912,PLR0915
    *,
    traj: TrajectoryData,
    walkable_area: Optional[WalkableArea] = None,
    measurement_areas: Optional[List[MeasurementArea]] = None,
    measurement_lines: Optional[List[MeasurementLine]] = None,
    color_data: Optional[pd.DataFrame] = None,
    color_column: Optional[str] = None,
    frame_step: int = 1,
    realtime_factor: float = 1.0,
    trail_length: int = 0,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.animation.FuncAnimation:
    """Animate trajectory positions frame-by-frame.

    Returns a :class:`matplotlib.animation.FuncAnimation` that the caller
    renders in the appropriate context:

    - Jupyter: ``from IPython.display import HTML; HTML(anim.to_jshtml())``
    - Interactive window: ``plt.show()``
    - File: ``anim.save("output.mp4")`` (requires *ffmpeg*) or
      ``anim.save("output.gif")`` (requires *Pillow*)

    Args:
        traj (TrajectoryData): trajectory to animate
        walkable_area (WalkableArea, optional): displayed as static background
        measurement_areas (List[MeasurementArea], optional): displayed as
            static background
        measurement_lines (List[MeasurementLine], optional): displayed as
            static background
        color_data (pd.DataFrame, optional): per-pedestrian per-frame scalar
            values used to color the markers. Must contain
            :data:`~pedpy.column_identifier.ID_COL` and
            :data:`~pedpy.column_identifier.FRAME_COL` plus the column named
            by *color_column* (e.g. output of
            :func:`~pedpy.methods.speed_calculator.compute_individual_speed`).
        color_column (str, optional): column in *color_data* to map to marker
            colors. Required when *color_data* is provided.
        frame_step (int): step between animated frames, at least 1
            (default 1)
        realtime_factor (float): playback speed relative to real time,
            e.g. 2 plays twice as fast (default 1)
        trail_length (int): number of past frames to draw as a fading trail
            behind each pedestrian. 0 = no trail (default). Pass a large
            number (e.g. 10 000) to show the full trajectory history.
        axes (matplotlib.axes.Axes, optional): axes to draw on;
            a new figure is created when None
        kwargs: additional appearance parameters, see below

    Keyword Args:
        ped_color (optional): marker color when *color_data* is not provided
        ped_size (optional): marker size (default 20)
        ped_marker (optional): marker style (default ``"o"``)
        ped_alpha (optional): marker alpha (default 1.0)
        cmap (optional): colormap name when *color_data* is provided
            (default ``"jet"``), pedestrians without a value are drawn grey
        vmin (optional): colormap lower bound (default: data minimum)
        vmax (optional): colormap upper bound (default: data maximum)
        cb_label (optional): colorbar label (defaults to *color_column* name)
        ma_line_color (optional): border color of measurement areas
        ma_line_width (optional): border line width of measurement areas
        ma_color (optional): fill color of measurement areas
        ma_alpha (optional): fill alpha of measurement areas
        ml_color (optional): color of measurement lines
        ml_width (optional): line width of measurement lines
        trail_color (optional): color of the trail lines (default: same as
            *ped_color*)
        trail_width (optional): line width of the trail (default 1.0)
        border_line_color (optional): walkable area border color
        border_line_width (optional): walkable area border line width
        hole_color (optional): color of walkable area holes
        hole_alpha (optional): alpha of walkable area holes
        title (optional): axes title
        x_label (optional): x-axis label
        y_label (optional): y-axis label

    Returns:
        :class:`matplotlib.animation.FuncAnimation`
    """
    if frame_step < 1:
        raise PedPyValueError(f"frame_step needs to be at least 1, got {frame_step}.")
    if realtime_factor <= 0:
        raise PedPyValueError(f"realtime_factor needs to be greater than 0, got {realtime_factor}.")
    if color_data is not None and (color_column is None or color_column not in color_data.columns):
        raise PedPyValueError(f"color_column needs to name a column of color_data, got {color_column!r}.")

    ped_color = kwargs.pop("ped_color", PEDPY_RED)
    ped_size = kwargs.pop("ped_size", 20)
    ped_marker = kwargs.pop("ped_marker", "o")
    ped_alpha = kwargs.pop("ped_alpha", 1.0)
    trail_color_rgb = np.array(to_rgb(kwargs.pop("trail_color", ped_color)))
    trail_width = kwargs.pop("trail_width", 1.0)
    cmap_name = kwargs.pop("cmap", "jet")
    vmin = kwargs.pop("vmin", None)
    vmax = kwargs.pop("vmax", None)
    cb_label = kwargs.pop("cb_label", None)

    ma_line_color = kwargs.pop("ma_line_color", PEDPY_BLUE)
    ma_line_width = kwargs.pop("ma_line_width", 1.0)
    ma_color = kwargs.pop("ma_color", PEDPY_BLUE)
    ma_alpha = kwargs.pop("ma_alpha", 0.2)
    ml_color = kwargs.pop("ml_color", PEDPY_BLUE)
    ml_width = kwargs.pop("ml_width", 1.0)

    title = kwargs.pop("title", "")
    x_label = kwargs.pop("x_label", "x / m")
    y_label = kwargs.pop("y_label", "y / m")

    if axes is None:
        _, axes = plt.subplots()
    fig = axes.get_figure(root=True)
    if fig is None:
        raise PedPyRuntimeError("The axes are not part of a figure.")

    # Draw static background elements once
    if walkable_area is not None:
        plot_walkable_area(walkable_area=walkable_area, axes=axes, **kwargs)

    if measurement_areas is not None:
        for ma in measurement_areas:
            _plot_polygon(
                axes=axes,
                polygon=ma.polygon,
                line_color=ma_line_color,
                line_width=ma_line_width,
                polygon_alpha=ma_alpha,
                polygon_color=ma_color,
            )

    if measurement_lines is not None:
        for ml in measurement_lines:
            axes.plot(*ml.xy, color=ml_color, linewidth=ml_width)

    _setup_animation_axes(
        axes,
        bounds=walkable_area.bounds if walkable_area is not None else traj.bounds,
        x_label=x_label,
        y_label=y_label,
    )
    title_artist = axes.title

    trail_collection = LineCollection([], linewidths=trail_width, zorder=4)
    axes.add_collection(trail_collection)

    use_color_data = color_data is not None and color_column is not None

    # Flatten all data into numpy arrays once, sorted by frame, so that the
    # per-frame update only has to slice them
    frame_data = traj.data[[ID_COL, FRAME_COL, X_COL, Y_COL]]
    if color_data is not None and color_column is not None:
        color_values = color_data[[ID_COL, FRAME_COL]].assign(_color=color_data[color_column].to_numpy(dtype=float))
        frame_data = frame_data.merge(color_values, on=[ID_COL, FRAME_COL], how="left")
    frame_data = frame_data.sort_values(FRAME_COL, kind="stable")
    ids = frame_data[ID_COL].to_numpy()
    frame_arr = frame_data[FRAME_COL].to_numpy()
    xy = frame_data[[X_COL, Y_COL]].to_numpy()
    colors = frame_data["_color"].to_numpy() if use_color_data else np.empty(0)

    unique_frames, frame_slices = _slice_by_frame(frame_arr)

    if trail_length > 0:
        # Same data ordered by (id, frame): the trail of a pedestrian is a contiguous slice
        id_order = np.lexsort((frame_arr, ids))
        id_rank = np.empty_like(id_order)  # position of each frame-ordered row in id order
        id_rank[id_order] = np.arange(len(id_order))
        trail_ids = ids[id_order]
        trail_xy = xy[id_order]
        trail_segments = np.stack([trail_xy[:-1], trail_xy[1:]], axis=1)
        is_first = np.concatenate([[True], trail_ids[1:] != trail_ids[:-1]])
        ped_first_row = np.maximum.accumulate(np.where(is_first, np.arange(len(trail_ids)), 0))
        if use_color_data:
            # A segment takes the last known value of its pedestrian at its start
            trail_values = pd.Series(colors[id_order]).groupby(trail_ids).ffill().to_numpy()

    if use_color_data:
        if vmin is None:
            vmin = float(np.nanmin(colors))
        if vmax is None:
            vmax = float(np.nanmax(colors))
        norm = Normalize(vmin=vmin, vmax=vmax)
        # Pedestrians without a value (e.g. frames excluded from the speed) are drawn grey instead of invisible
        cmap = mpl.colormaps[cmap_name].with_extremes(bad=PEDPY_GREY)
        # Dummy point so PathCollection has cmap/norm initialized; cleared by _init
        scatter = axes.scatter(
            [0],
            [0],
            c=[vmin],
            cmap=cmap,
            norm=norm,
            s=ped_size,
            marker=ped_marker,
            alpha=ped_alpha,
            zorder=5,
        )
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        fig.colorbar(sm, cax=_animation_colorbar_axes(axes), label=cb_label if cb_label is not None else color_column)
    else:
        scatter = axes.scatter(
            [0],
            [0],
            color=ped_color,
            s=ped_size,
            marker=ped_marker,
            alpha=ped_alpha,
            zorder=5,
        )

    frames = unique_frames[::frame_step].tolist()

    def _init() -> tuple[matplotlib.artist.Artist, ...]:
        scatter.set_offsets(np.empty((0, 2)))
        if use_color_data:
            scatter.set_array(np.array([]))
        trail_collection.set_segments([])
        title_artist.set_text(title)
        return scatter, trail_collection, title_artist

    def _update_trails(start: int, end: int) -> None:
        # Trail of each pedestrian in the frame: the (up to) trail_length
        # segments leading to its current row in the id-ordered data
        last = id_rank[start:end]
        first = np.maximum(last - trail_length, ped_first_row[last])
        counts = last - first
        total = int(counts.sum())
        if total == 0:
            trail_collection.set_segments([])
            return

        offsets = np.cumsum(counts) - counts
        pos = np.arange(total) - np.repeat(offsets, counts)
        seg_idx = np.repeat(first, counts) + pos
        # Alpha fades linearly from near-0 (oldest) to 1 (newest)
        alphas = (pos + 1) / np.repeat(counts, counts)
        if use_color_data:
            rgba = sm.to_rgba(trail_values[seg_idx])
            rgba[:, 3] = alphas
        else:
            rgba = np.column_stack([np.broadcast_to(trail_color_rgb, (total, 3)), alphas])
        # the stubs reject numpy arrays, which matplotlib accepts
        trail_collection.set_segments(trail_segments[seg_idx])  # type: ignore[arg-type]
        trail_collection.set_color(rgba)  # type: ignore[arg-type]

    def _update(frame: int) -> tuple[matplotlib.artist.Artist, ...]:
        start, end = frame_slices[frame]
        scatter.set_offsets(xy[start:end])
        if use_color_data:
            scatter.set_array(colors[start:end])
        if trail_length > 0:
            _update_trails(start, end)

        title_artist.set_text(_animation_frame_title(title, frame, traj.frame_rate))
        return scatter, trail_collection, title_artist

    return matplotlib.animation.FuncAnimation(
        fig,
        _update,
        init_func=_init,
        frames=frames,
        interval=_animation_interval(traj.frame_rate, frame_step, realtime_factor),
        blit=False,  # the frame counter is in the title, outside the blitted axes area
    )


def animate_voronoi_cells(  # noqa: PLR0915
    *,
    voronoi_data: pd.DataFrame,
    traj_data: Optional[TrajectoryData] = None,
    walkable_area: Optional[WalkableArea] = None,
    measurement_area: Optional[MeasurementArea] = None,
    color_by_column: str = DENSITY_COL,
    frame_step: int = 1,
    realtime_factor: float = 1.0,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.animation.FuncAnimation:
    """Animate the individual Voronoi cells frame-by-frame.

    Each pedestrian's Voronoi cell is drawn and colored by the values in
    *color_by_column*. Only the outer border of the cells is drawn, holes in
    cells are not displayed. The returned
    :class:`matplotlib.animation.FuncAnimation` is rendered by the caller,
    see :func:`animate_trajectories` for the options.

    Args:
        voronoi_data (pd.DataFrame): individual Voronoi data as returned by
            :func:`~method_utils.compute_individual_voronoi_polygons`, needs
            to contain the columns 'id', 'frame', 'polygon' and the column
            named by *color_by_column*
        traj_data (TrajectoryData, optional): adds the pedestrian positions
            to the animation if provided, also used for the frame rate
        walkable_area (WalkableArea, optional): displayed as static background
        measurement_area (MeasurementArea, optional): displayed as static
            background
        color_by_column (str): column in *voronoi_data* used to color the
            cells (default: :data:`~pedpy.column_identifier.DENSITY_COL`)
        frame_step (int): step between animated frames, at least 1
            (default 1)
        realtime_factor (float): playback speed relative to real time,
            e.g. 2 plays twice as fast (default 1). Without *traj_data* the
            frame rate is unknown, then 1 means 50 ms per animated frame.
        axes (matplotlib.axes.Axes, optional): axes to draw on;
            a new figure is created when None
        kwargs: additional appearance parameters, see below

    Keyword Args:
        title (optional): axes title
        x_label (optional): x-axis label
        y_label (optional): y-axis label
        ped_color (optional): color of the pedestrian positions
        ped_size (optional): size of the pedestrian positions (default 15)
        voronoi_border_color (optional): border color of the Voronoi cells
        voronoi_border_width (optional): border width of the Voronoi cells
        voronoi_alpha (optional): alpha of the Voronoi cells
        cmap (optional): colormap of the cells (default ``"YlGn"``)
        vmin (optional): colormap lower bound (default: data minimum)
        vmax (optional): colormap upper bound (default: data maximum)
        show_colorbar (optional): display a colorbar (default True)
        cb_label (optional): colorbar label (defaults to a label matching
            *color_by_column*)
        ma_line_color (optional): border color of the measurement area
        ma_line_width (optional): border line width of the measurement area
        ma_color (optional): fill color of the measurement area
        ma_alpha (optional): fill alpha of the measurement area
        border_line_color (optional): walkable area border color
        border_line_width (optional): walkable area border line width
        hole_color (optional): color of walkable area holes
        hole_alpha (optional): alpha of walkable area holes

    Returns:
        :class:`matplotlib.animation.FuncAnimation`
    """
    if frame_step < 1:
        raise PedPyValueError(f"frame_step needs to be at least 1, got {frame_step}.")
    if realtime_factor <= 0:
        raise PedPyValueError(f"realtime_factor needs to be greater than 0, got {realtime_factor}.")
    if color_by_column not in voronoi_data.columns:
        raise PedPyValueError(f"Column '{color_by_column}' not found in voronoi_data.")

    title = kwargs.pop("title", "")
    x_label = kwargs.pop("x_label", "x / m")
    y_label = kwargs.pop("y_label", "y / m")
    ped_color = kwargs.pop("ped_color", PEDPY_BLUE)
    ped_size = kwargs.pop("ped_size", 15)
    voronoi_border_color = kwargs.pop("voronoi_border_color", PEDPY_BLUE)
    voronoi_border_width = kwargs.pop("voronoi_border_width", 1)
    voronoi_alpha = kwargs.pop("voronoi_alpha", 1)
    cmap_name = kwargs.pop("cmap", "YlGn")
    vmin = kwargs.pop("vmin", None)
    vmax = kwargs.pop("vmax", None)
    show_colorbar = kwargs.pop("show_colorbar", True)
    cb_label = kwargs.pop("cb_label", None)
    ma_line_color = kwargs.pop("ma_line_color", PEDPY_BLUE)
    ma_line_width = kwargs.pop("ma_line_width", 1.0)
    ma_color = kwargs.pop("ma_color", PEDPY_BLUE)
    ma_alpha = kwargs.pop("ma_alpha", 0.2)

    if axes is None:
        _, axes = plt.subplots()
    fig = axes.get_figure(root=True)
    if fig is None:
        raise PedPyRuntimeError("The axes are not part of a figure.")

    if walkable_area is not None:
        plot_walkable_area(walkable_area=walkable_area, axes=axes, **kwargs)

    if measurement_area is not None:
        _plot_polygon(
            axes=axes,
            polygon=measurement_area.polygon,
            line_color=ma_line_color,
            line_width=ma_line_width,
            polygon_alpha=ma_alpha,
            polygon_color=ma_color,
        )

    # Sort by frame once, so that the per-frame update only has to slice
    data = voronoi_data
    if traj_data is not None:
        data = data.drop(columns=[X_COL, Y_COL], errors="ignore").merge(
            traj_data.data[[ID_COL, FRAME_COL, X_COL, Y_COL]], on=[ID_COL, FRAME_COL]
        )
    data = data.sort_values(FRAME_COL, kind="stable")
    frame_arr = data[FRAME_COL].to_numpy()
    polygons = data[POLYGON_COL].to_numpy()
    values = data[color_by_column].to_numpy(dtype=float)
    positions = data[[X_COL, Y_COL]].to_numpy() if traj_data is not None else None

    unique_frames, frame_slices = _slice_by_frame(frame_arr)

    _setup_animation_axes(
        axes,
        bounds=walkable_area.bounds
        if walkable_area is not None
        else traj_data.bounds
        if traj_data is not None
        else tuple(shapely.total_bounds(polygons)),
        x_label=x_label,
        y_label=y_label,
    )
    title_artist = axes.title

    cells = PolyCollection(
        [],
        cmap=cmap_name,
        norm=Normalize(
            vmin=float(np.nanmin(values)) if vmin is None else vmin,
            vmax=float(np.nanmax(values)) if vmax is None else vmax,
        ),
        edgecolors=voronoi_border_color,
        linewidths=voronoi_border_width,
        alpha=voronoi_alpha,
        zorder=3,
    )
    axes.add_collection(cells)
    heads = axes.scatter([], [], color=ped_color, s=ped_size, zorder=5)

    if show_colorbar:
        if cb_label is None:
            cb_label = {DENSITY_COL: r"$\rho$ / $\frac{1}{m^2}$", SPEED_COL: r"v / $\frac{m}{s}$"}.get(
                color_by_column, color_by_column
            )
        fig.colorbar(cells, cax=_animation_colorbar_axes(axes), label=cb_label)

    frame_rate = traj_data.frame_rate if traj_data is not None else 0

    def _init() -> tuple[matplotlib.artist.Artist, ...]:
        cells.set_verts([])
        cells.set_array(np.array([]))
        heads.set_offsets(np.empty((0, 2)))
        title_artist.set_text(title)
        return cells, heads, title_artist

    def _update(frame: int) -> tuple[matplotlib.artist.Artist, ...]:
        start, end = frame_slices[frame]
        cells.set_verts([shapely.get_coordinates(polygon.exterior) for polygon in polygons[start:end]])
        cells.set_array(values[start:end])
        if positions is not None:
            heads.set_offsets(positions[start:end])
        title_artist.set_text(_animation_frame_title(title, frame, frame_rate))
        return cells, heads, title_artist

    return matplotlib.animation.FuncAnimation(
        fig,
        _update,
        init_func=_init,
        frames=unique_frames[::frame_step].tolist(),
        interval=_animation_interval(frame_rate, frame_step, realtime_factor),
        blit=False,  # the frame counter is in the title, outside the blitted axes area
    )


_PNG_FRAME = re.compile(r'data:image/png;base64,([^"]+)')


def _quantize_png_frame(match: re.Match[str]) -> str:
    # b64decode skips the line continuations of the JavaScript string
    with Image.open(io.BytesIO(base64.b64decode(match.group(1)))) as frame:
        # FASTOCTREE keeps the gradient of a colorbar, MEDIANCUT merges its shades into visible bands
        palette = frame.convert("RGB").quantize(colors=256, method=Image.Quantize.FASTOCTREE)
    png = io.BytesIO()
    palette.save(png, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()


def animation_to_jshtml(animation: matplotlib.animation.Animation) -> str:
    """Convert an animation to HTML with playback controls, with frames reduced to 256 colors.

    Like :meth:`matplotlib.animation.Animation.to_jshtml`, but each frame is
    stored as a 256-color PNG. This is less than half the size, without a
    visible difference for the plots of PedPy. In a notebook, display it with
    ``from IPython.display import HTML; HTML(animation_to_jshtml(anim))``.

    The size limit of matplotlib (``animation.embed_limit``) applies to the
    frames before they are reduced.

    Args:
        animation (matplotlib.animation.Animation): animation to convert, e.g.
            from :func:`animate_trajectories`

    Returns:
        HTML of the animation as string
    """
    return _PNG_FRAME.sub(_quantize_png_frame, animation.to_jshtml())


def plot_measurement_setup(
    *,
    traj: Optional[TrajectoryData] = None,
    walkable_area: Optional[WalkableArea] = None,
    measurement_areas: Optional[List[MeasurementArea]] = None,
    measurement_lines: Optional[List[MeasurementLine]] = None,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the given measurement setup in 2D.

    Args:
        traj (TrajectoryData, optional): Trajectory object to plot
        walkable_area (WalkableArea, optional): WalkableArea object to plot
        measurement_areas (List[MeasurementArea], optional): List of
            measurement areas to plot
        measurement_lines (List[MeasurementLine], optional): List of
            measurement lines to plot
        axes (matplotlib.axes.Axes, optional): Axes to plot on,
            if None new will be created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        ma_line_color (optional): color of the measurement areas borders
        ma_line_width (optional): line width of the measurement areas borders
        ma_color (optional): fill color of the measurement areas
        ma_alpha (optional): alpha of measurement area fill color
        ml_color (optional): color of the measurement lines
        ml_width (optional): line width of the measurement lines
        traj_color (optional): color of the trajectories
        traj_width (optional): width of the trajectories
        traj_alpha (optional): alpha of the trajectories
        traj_start_marker (optional): marker to indicate the start of the
            trajectory
        traj_start_color (optional): color of the start marker, defaults to
            traj_color if not set
        traj_start_marker_size (optional): size of the start marker
        traj_start_marker_alpha (optional): alpha of the start marker
        traj_end_marker (optional): marker to indicate the end of the
            trajectory
        traj_end_color (optional): color of the end marker, defaults to
            traj_color if not set
        traj_end_marker_size (optional): size of the end marker
        traj_end_marker_alpha (optional): alpha of the end marker
        traj_frame (optional): frame number at which to plot a position
            marker for each pedestrian
        traj_frame_marker (optional): marker style for the frame position
            markers
        traj_frame_color (optional): color of the frame position markers,
            defaults to traj_color if not set
        traj_frame_marker_size (optional): size of the frame position markers
        traj_frame_marker_alpha (optional): alpha of the frame position markers
        border_line_color (optional): color of the lines of the borders
        border_line_width (optional): line width of the lines of the borders
        hole_color (optional): background color of holes/geometries
        hole_alpha (optional): alpha of background color for holes/geometries
        title (optional): title of the plot
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis

    Returns:
        matplotlib.axes.Axes instance where the measurement setup is plotted
    """
    ma_line_color = kwargs.pop("ma_line_color", PEDPY_BLUE)
    ma_line_width = kwargs.pop("ma_line_width", 1.0)
    ma_color = kwargs.pop("ma_color", PEDPY_BLUE)
    ma_alpha = kwargs.pop("ma_alpha", 0.2)

    ml_color = kwargs.pop("ml_color", PEDPY_BLUE)
    ml_width = kwargs.pop("ml_width", 1.0)

    title = kwargs.pop("title", "")
    x_label = kwargs.pop("x_label", r"x / m")
    y_label = kwargs.pop("y_label", r"y / m")

    if axes is None:
        axes = plt.gca()

    if measurement_areas is not None:
        for measurement_area in measurement_areas:
            _plot_polygon(
                axes=axes,
                polygon=measurement_area.polygon,
                line_color=ma_line_color,
                line_width=ma_line_width,
                polygon_alpha=ma_alpha,
                polygon_color=ma_color,
            )

    if walkable_area is not None:
        plot_walkable_area(walkable_area=walkable_area, axes=axes, **kwargs)

    if traj is not None:
        plot_trajectories(traj=traj, walkable_area=None, axes=axes, **kwargs)

    if measurement_lines is not None:
        for measurement_line in measurement_lines:
            axes.plot(*measurement_line.xy, color=ml_color, linewidth=ml_width)

    axes.set_title(title)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)

    return axes


def plot_voronoi_cells(  # noqa: PLR0912,PLR0915
    *,
    voronoi_data: pd.DataFrame,
    frame: int,
    traj_data: Optional[TrajectoryData] = None,
    walkable_area: Optional[WalkableArea] = None,
    measurement_area: Optional[MeasurementArea] = None,
    axes: Optional[matplotlib.axes.Axes] = None,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """Plot the Voronoi cells, walkable able, and measurement area in 2D.

    Args:
        voronoi_data (pd.DataFrame): voronoi polygon data as returned by
            :func:`~density_calculator.compute_voronoi_density`
        frame (int): frame index
        traj_data (TrajectoryData, optional): Will add pedestrian positions
            to the plot if provided.
        walkable_area (WalkableArea, optional): WalkableArea object to plot
        measurement_area (MeasurementArea, optional): measurement area used to
            compute the Voronoi cells
        axes (matplotlib.axes.Axes, optional): Axes to plot on,
            if None new will be created
        kwargs: Additional parameters to change the plot appearance, see
            below for list of usable keywords

    Keyword Args:
        title (optional): title of the plot
        x_label (optional): label on the x-axis
        y_label (optional): label on the y-axis
        ped_color (optional): color used to display current ped positions
        ped_size (optional): size of the marker of the current ped positions
        voronoi_border_color (optional): border color of Voronoi cells
        voronoi_border_width (optional): border width of the Voronoi cells
        voronoi_inside_ma_alpha (optional): alpha of part of Voronoi cell
            inside the measurement area, data needs to contain column
            "intersection"!
        voronoi_outside_ma_alpha (optional): alpha of part of Voronoi cell
            outside the measurement area
        color_by_column (str, optional): Optionally provide a column name to
            specify the data to color the cell. Only supports Integer and
            Float data types. E.g. color_by_column `DENSITY_COL`
        vmin (optional): vmin of colormap, only used when color_mode != "id"
        vmax (optional): vmax of colormap, only used when color_mode != "id"
        cmap (optional): colormap used for
        show_colorbar (optional): colorbar is displayed, only used when
            color_mode != "id"
        cb_location (optional): location of the colorbar, only used when
            color_mode != "id"
        cb_label (optional): label of colorbar
        ma_line_color (optional): color of the measurement areas borders
        ma_line_width (optional): line width of the measurement areas borders
        ma_color (optional): fill color of the measurement areas
        ma_alpha (optional): alpha of measurement area fill color
        ml_color (optional): color of the measurement lines
        ml_width (optional): line width of the measurement lines
        line_color (optional): color of the borders
        line_width (optional): line width of the borders
        hole_color (optional): background color of holes
        hole_alpha (optional): alpha of background color for holes

    Returns:
        matplotlib.axes.Axes instance where the Voronoi cells are plotted
    """
    title = kwargs.pop("title", "")
    x_label = kwargs.pop("x_label", r"x / m")
    y_label = kwargs.pop("y_label", r"y / m")

    ped_color = kwargs.pop("ped_color", PEDPY_BLUE)
    ped_size = kwargs.pop("ped_size", 5)
    voronoi_border_color = kwargs.pop("voronoi_border_color", PEDPY_BLUE)
    voronoi_border_width = kwargs.pop("voronoi_border_width", 1)
    voronoi_inside_ma_alpha = kwargs.pop("voronoi_inside_ma_alpha", 1)
    voronoi_outside_ma_alpha = kwargs.pop("voronoi_outside_ma_alpha", 1)

    vmin = kwargs.pop("vmin", None)
    vmax = kwargs.pop("vmax", None)
    cb_location = kwargs.pop("cb_location", "right")
    show_colorbar = kwargs.pop("show_colorbar", True)
    cb_label = kwargs.pop("cb_label", None)
    color_by_column = kwargs.pop("color_by_column", None)
    voronoi_colormap = plt.get_cmap(kwargs.pop("cmap", "YlGn"))

    if axes is None:
        axes = plt.gca()

    if measurement_area is not None:
        plot_measurement_setup(measurement_areas=[measurement_area], axes=axes, **kwargs)

    if traj_data:
        frame_data = voronoi_data[voronoi_data.frame == frame].drop(columns=[X_COL, Y_COL], errors="ignore")
        data = frame_data.merge(
            traj_data.data[[ID_COL, FRAME_COL, X_COL, Y_COL]],
            on=[ID_COL, FRAME_COL],
        )
    else:
        data = voronoi_data[voronoi_data.frame == frame]

    typ = ""
    if color_by_column:
        typ = data.dtypes[color_by_column]
        if typ == "float64":
            if not vmin:
                vmin = voronoi_data[color_by_column].min()
            if not vmax:
                vmax = voronoi_data[color_by_column].max()
            norm = mpl.colors.Normalize(vmin, vmax)
            scalar_mappable = mpl.cm.ScalarMappable(norm=norm, cmap=voronoi_colormap)
            color_mapper = scalar_mappable.to_rgba
        elif typ == "int64":
            voronoi_colormap = plt.get_cmap("tab20c")

            def forward(values):
                return values % 20

            def inverse(values):
                return forward(values)

            norm = mpl.colors.FuncNorm((forward, inverse), 0, 19)
            scalar_mappable = mpl.cm.ScalarMappable(norm=norm, cmap=voronoi_colormap)
            color_mapper = scalar_mappable.to_rgba
        else:
            pass

    for _, row in data.iterrows():
        poly = row[POLYGON_COL]

        if color_by_column:
            color = color_mapper(row[color_by_column])
        else:
            color = np.array([1, 1, 1])

        _plot_polygon(
            axes=axes,
            polygon=poly,
            line_color=voronoi_border_color,
            line_width=voronoi_border_width,
            polygon_color=color,
            polygon_alpha=voronoi_outside_ma_alpha,
            zorder=1,
        )

        if INTERSECTION_COL in data.columns:
            if not shapely.is_empty(row[INTERSECTION_COL]):
                intersection_poly = row[INTERSECTION_COL]
                _plot_polygon(
                    axes=axes,
                    polygon=intersection_poly,
                    line_color="none",
                    polygon_color=color,
                    polygon_alpha=voronoi_inside_ma_alpha,
                    zorder=1,
                )

        if traj_data:
            axes.scatter(row[X_COL], row[Y_COL], color=ped_color, s=ped_size)

    if show_colorbar:
        if color_by_column and typ == "float64":
            if color_by_column == DENSITY_COL:
                label = "$\\rho$ / $\\frac{1}{m^2}$"
            elif color_by_column == SPEED_COL:
                label = r"v / $\frac{m}{s}$"
            elif color_by_column == ID_COL:
                label = "Id"
            else:
                label = " "

            if cb_label is not None:
                label = cb_label

        plt.colorbar(
            scalar_mappable,
            ax=axes,
            label=label,
            shrink=0.4,
            location=cb_location,
        )

    if walkable_area is not None:
        plot_walkable_area(axes=axes, walkable_area=walkable_area, **kwargs)
    axes.set_title(title)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    return axes
