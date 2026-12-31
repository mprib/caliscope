import csv
import logging
from pathlib import Path

import pandas as pd

from caliscope.tracker import Tracker

logger = logging.getLogger(__name__)


def xyz_to_wide_labelled(xyz: pd.DataFrame, tracker: Tracker) -> pd.DataFrame:
    """
    Will save a csv file in the same directory as the long xyz point data
    Column headings will be based on the keypoint_id names in the Tracker
    """

    # save out named data in a tabular format
    xyz = xyz.rename(
        {
            "x_coord": "x",
            "y_coord": "y",
            "z_coord": "z",
        },
        axis=1,
    )
    # object_id dropped: single-object assumption. Multi-object needs a revised export format.
    xyz = xyz[["sync_index", "keypoint_id", "x", "y", "z"]]

    xyz["point_name"] = xyz["keypoint_id"].map(tracker.get_point_name)
    # pivot the DataFrame wider
    df_wide = xyz.pivot_table(index=["sync_index"], columns="point_name", values=["x", "y", "z"])
    # flatten the column names
    df_wide.columns = ["{}_{}".format(y, x) for x, y in df_wide.columns]
    # reset the index
    df_wide = df_wide.reset_index()
    # merge the rows with the same sync_index
    df_merged = df_wide.groupby("sync_index").agg("first")
    # sort the dataframe
    df_merged = df_merged.sort_index(axis=1, ascending=True)
    return df_merged


def xyz_to_trc(xyz: pd.DataFrame, tracker: Tracker, target_path: Path) -> None:
    """
    Will save a .trc file in the same folder as the long xyz data.
    Uses frame_time from the xyz DataFrame directly (carried through from triangulation).
    """
    wide = xyz_to_wide_labelled(xyz, tracker)
    # A marker can itself contain underscores. Use one order for the header and data.
    tracked_points = sorted({col.rsplit("_", 1)[0] for col in wide.columns if not col.startswith("face")})
    coordinates = [f"{marker}_{axis}" for marker in tracked_points for axis in ("x", "y", "z")]
    trajectories = wide.reindex(columns=coordinates)

    sync_time = xyz.groupby("sync_index")["frame_time"].mean()
    trajectories.insert(0, "Time", (sync_time - sync_time.min()).round(3))
    trajectories.sort_values("Time", inplace=True)
    intervals = trajectories["Time"].diff()
    mean_frame_rate = intervals.apply(lambda dt: 1 / dt if dt != 0 else 0).mean()

    num_markers = len(tracked_points)
    data_rate = int(mean_frame_rate)
    units = "m"
    orig_data_start_frame = 0
    num_frames = len(trajectories)

    trc_path = Path(target_path.parent, f"{target_path.stem}.trc")
    trc_filename = str(trc_path)

    # this will create the formatted .trc file
    with open(trc_path, "wt", newline="", encoding="utf-8") as out_file:
        tsv_writer = csv.writer(out_file, delimiter="\t")
        tsv_writer.writerow(["PathFileType", "4", "(X/Y/Z)", trc_filename])
        tsv_writer.writerow(
            [
                "DataRate",
                "CameraRate",
                "NumFrames",
                "NumMarkers",
                "Units",
                "OrigDataRate",
                "OrigDataStartFrame",
                "OrigNumFrames",
            ]
        )
        tsv_writer.writerow(
            [
                data_rate,
                data_rate,
                num_frames,
                num_markers,
                units,
                data_rate,
                orig_data_start_frame,
                num_frames,
            ]
        )

        # create names of trajectories, skipping two columns (top of table)
        header_names = ["Frame#", "Time"]
        for trajectory in tracked_points:
            header_names.append(trajectory)
            header_names.append("")
            header_names.append("")

        tsv_writer.writerow(header_names)

        # create labels for x,y,z axes (below landmark names in header)
        header_names = ["", ""]
        for i in range(1, len(tracked_points) + 1):
            header_names.append("X" + str(i))
            header_names.append("Y" + str(i))
            header_names.append("Z" + str(i))

        tsv_writer.writerow(header_names)

        tsv_writer.writerow([])
        # The sync index supplies the frame number.
        for frame, *values in trajectories.itertuples(index=True, name=None):
            tsv_writer.writerow([int(frame), *values])
