import os
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict
from datetime import datetime
import pulp
from multiprocessing import Pool
import logging
import psutil
import traceback
import time
import sys
import math
from scipy.stats import pearsonr
from scipy.stats import spearmanr
from deap import base, creator, tools, algorithms
import random
import json  # Add this to your imports at the top
import os
import signal


pd.set_option('display.max_rows', 100000)
pd.set_option('display.max_columns', 5000)
pd.set_option('display.width', 10000)

# Define feature columns (move this to the top or load dynamically later)
selected_columns = ['DateRank_Salary', 'DateRank_Inj', 'DateRank_Spread', 'DateRank_Def_v_Pos', 'DateRank_FPs',
                    'DateRank_STDV', 'DateRank_Min', 'DateRank_FGA', 'DateRank_Pts', 'DateRank_Reb', 'DateRank_Ast',
                    'DateRank_Stl', 'DateRank_Blk', 'DateRank_Tov', 'DateRank_USG', 'DateRank_FPPM', 'DateRank_AVG_36',
                    'DateRank_STDV_36', 'DateRank_Floor', 'DateRank_Ceiling', 'DateRank_STDV1', 'DateRank_FPPM1',
                    'DateRank_Proj_Mins', 'DateRank_FPPM2', 'DateRank_Mins', 'DateRank_Value', 'DateRank_Start',
                    'DateRank_Projected_Own', 'DateRank_Projected_Points', 'GameRank_Salary', 'GameRank_Inj',
                    'GameRank_Def_v_Pos', 'GameRank_FPs', 'GameRank_STDV', 'GameRank_Min', 'GameRank_FGA',
                    'GameRank_Pts', 'GameRank_Reb', 'GameRank_Ast', 'GameRank_Stl', 'GameRank_Blk', 'GameRank_Tov',
                    'GameRank_USG', 'GameRank_FPPM', 'GameRank_AVG_36', 'GameRank_STDV_36', 'GameRank_Floor',
                    'GameRank_Ceiling', 'GameRank_STDV1', 'GameRank_FPPM1', 'GameRank_Proj_Mins', 'GameRank_FPPM2',
                    'GameRank_Mins', 'GameRank_Value', 'GameRank_Start', 'GameRank_Projected_Own',
                    'GameRank_Projected_Points', 'TeamDateRank_Salary', 'TeamDateRank_Inj', 'TeamDateRank_Def_v_Pos',
                    'TeamDateRank_FPs', 'TeamDateRank_STDV', 'TeamDateRank_Min', 'TeamDateRank_FGA',
                    'TeamDateRank_Pts', 'TeamDateRank_Reb', 'TeamDateRank_Ast', 'TeamDateRank_Stl', 'TeamDateRank_Blk',
                    'TeamDateRank_Tov', 'TeamDateRank_USG', 'TeamDateRank_FPPM', 'TeamDateRank_AVG_36',
                    'TeamDateRank_STDV_36', 'TeamDateRank_Floor', 'TeamDateRank_Ceiling', 'TeamDateRank_STDV1',
                    'TeamDateRank_FPPM1', 'TeamDateRank_Proj_Mins', 'TeamDateRank_FPPM2', 'TeamDateRank_Mins',
                    'TeamDateRank_Value', 'TeamDateRank_Start', 'TeamDateRank_Projected_Own',
                    'TeamDateRank_Projected_Points', 'GlobalRank_Salary', 'GlobalRank_Inj', 'GlobalRank_Spread',
                    'GlobalRank_Def_v_Pos', 'GlobalRank_FPs', 'GlobalRank_STDV', 'GlobalRank_Min',
                    'GlobalRank_FGA', 'GlobalRank_Pts', 'GlobalRank_Reb', 'GlobalRank_Ast', 'GlobalRank_Stl',
                    'GlobalRank_Blk', 'GlobalRank_Tov', 'GlobalRank_USG', 'GlobalRank_FPPM', 'GlobalRank_AVG_36',
                    'GlobalRank_STDV_36', 'GlobalRank_Floor', 'GlobalRank_Ceiling', 'GlobalRank_STDV1',
                    'GlobalRank_FPPM1', 'GlobalRank_Proj_Mins', 'GlobalRank_FPPM2', 'GlobalRank_Mins',
                    'GlobalRank_Value', 'GlobalRank_Start', 'GlobalRank_Projected_Own', 'GlobalRank_Projected_Points',
                    'Rank_Min', 'Rank_Max', 'Rank_Mean', 'Rank_Median', 'Rank_Std',
                    'Salary', 'Inj', 'Home', 'Fav', 'Spread', 'Def_v_Pos', 'FPs', 'STDV', 'Min',
                    'FGA', 'Pts', 'Reb', 'Ast', 'Stl', 'Blk', 'Tov', 'USG', 'FPPM', 'AVG_36', 'STDV_36', 'Floor',
                    'Ceiling',
                    'STDV1', 'FPPM1', 'Proj_Mins', 'FC_Proj', 'FPPM2', 'Mins', 'Value', 'Start', 'Projected_Own',
                    'Projected_Points','Last_Game_Proj_Error', 'Own_Trend', 'Salary_Value_Gap', 'Points_Value_Ratio',
                    'Slate_Own_Pressure', 'FPs_USG_Ratio', 'ActScore_Volatility', 'Own_Error', 'Player_Opp_ActScore',
                    'Fatigue_Factor', 'Opp_Strength', 'Def_v_Pos_FPs_Interaction', 'FGA_Mins_Interaction',
                    'Ast_Own_Interaction', 'Points_Own_Interaction', 'Slate_ActScore_Min', 'Slate_ActScore_Max',
                    'Slate_ActScore_Mean', 'Slate_ActScore_Median', 'Slate_ActScore_Std', 'Slate_ActScore_Sum',
                    'Slate_ActValue_Min', 'Slate_ActValue_Max', 'Slate_ActValue_Mean', 'Slate_ActValue_Median',
                    'Slate_ActValue_Std', 'Slate_ActValue_Sum', 'Slate_ActMinutes_Min', 'Slate_ActMinutes_Max',
                    'Slate_ActMinutes_Mean', 'Slate_ActMinutes_Median', 'Slate_ActMinutes_Std', 'Slate_ActMinutes_Sum',
                    'Slate_Optimal_Own_Min', 'Slate_Optimal_Own_Mean', 'Slate_Optimal_Own_Median',
                    'Slate_Optimal_Own_Std', 'Slate_Optimal_Own_Sum', 'GamesSinceOutlier_ActScore',
                    'GamesSinceOutlier_ActValue', 'GamesSinceOutlier_Mins', 'GamesSinceOutlier_Optimal_Own',
                    'Is_Outlier_Profile', 'Boosted_Projected_Own_1', 'Boosted_Projected_Points_1',
                    'Boosted_Projected_Value_1', 'Boosted_Projected_Minutes_1', 'Boosted_Projected_Own_2',
                    'Boosted_Projected_Points_2', 'Boosted_Projected_Value_2', 'Boosted_Projected_Minutes_2',
                    'Boosted_Projected_Own_3', 'Boosted_Projected_Points_3', 'Boosted_Projected_Value_3',
                    'Boosted_Projected_Minutes_3', 'Boosted_Projected_Own_4', 'Boosted_Projected_Points_4',
                    'Boosted_Projected_Value_4', 'Boosted_Projected_Minutes_4', 'Boosted_Projected_Own_5',
                    'Boosted_Projected_Points_5', 'Boosted_Projected_Value_5', 'Boosted_Projected_Minutes_5',
                    'Boosted_Projected_Own_6', 'Boosted_Projected_Points_6', 'Boosted_Projected_Value_6',
                    'Boosted_Projected_Minutes_6', 'Boosted_Projected_Own_7'
                    ]

# selected_columns = ['VegasLine', 'VagasTeamPts', 'VegasOppPts', 'Salary', 'Inj', 'Home', 'Fav', 'Spread', 'Def_v_Pos',
# 'FPs', 'STDV', 'FGA', 'Pts', 'Reb', 'Ast', 'Stl', 'Blk', 'Tov', 'USG', 'FPPM', 'AVG_36', 'STDV_36', 'Floor',
# 'Ceiling', 'STDV1', 'FPPM1', 'Proj_Mins', 'FPPM2', 'Mins', 'Value', 'Start', 'Projected_Points', 'Projected_Own'
# , 'Game_Number', 'GameCount', 'Own_GameCount_Interaction', 'Valid_Player_Count', 'Slate_Own_Var', 'Slate_Own_Skew', 'Player_Density', 'Slate_Pts_Skew', 'Rolling_Min_ActScore_Min_3', 'Rolling_Max_ActScore_Min_3', 'Rolling_Mean_ActScore_Min_3', 'Rolling_Median_ActScore_Min_3', 'Rolling_Stdev_ActScore_Min_3', 'Rolling_Min_ActScore_Max_3', 'Rolling_Max_ActScore_Max_3', 'Rolling_Mean_ActScore_Max_3', 'Rolling_Median_ActScore_Max_3', 'Rolling_Stdev_ActScore_Max_3', 'Rolling_Min_ActScore_Mean_3', 'Rolling_Max_ActScore_Mean_3', 'Rolling_Mean_ActScore_Mean_3', 'Rolling_Median_ActScore_Mean_3', 'Rolling_Stdev_ActScore_Mean_3', 'Rolling_Min_ActScore_Median_3', 'Rolling_Max_ActScore_Median_3', 'Rolling_Mean_ActScore_Median_3', 'Rolling_Median_ActScore_Median_3', 'Rolling_Stdev_ActScore_Median_3', 'Rolling_Min_ActScore_Std_3', 'Rolling_Max_ActScore_Std_3', 'Rolling_Mean_ActScore_Std_3', 'Rolling_Median_ActScore_Std_3', 'Rolling_Stdev_ActScore_Std_3', 'Rolling_Min_ActScore_Sum_3', 'Rolling_Max_ActScore_Sum_3', 'Rolling_Mean_ActScore_Sum_3', 'Rolling_Median_ActScore_Sum_3', 'Rolling_Stdev_ActScore_Sum_3', 'Rolling_Min_ActValue_Min_3', 'Rolling_Max_ActValue_Min_3', 'Rolling_Mean_ActValue_Min_3', 'Rolling_Median_ActValue_Min_3', 'Rolling_Stdev_ActValue_Min_3', 'Rolling_Min_ActValue_Max_3', 'Rolling_Max_ActValue_Max_3', 'Rolling_Mean_ActValue_Max_3', 'Rolling_Median_ActValue_Max_3', 'Rolling_Stdev_ActValue_Max_3', 'Rolling_Min_ActValue_Mean_3', 'Rolling_Max_ActValue_Mean_3', 'Rolling_Mean_ActValue_Mean_3', 'Rolling_Median_ActValue_Mean_3', 'Rolling_Stdev_ActValue_Mean_3', 'Rolling_Min_ActValue_Median_3', 'Rolling_Max_ActValue_Median_3', 'Rolling_Mean_ActValue_Median_3', 'Rolling_Median_ActValue_Median_3', 'Rolling_Stdev_ActValue_Median_3', 'Rolling_Min_ActValue_Std_3', 'Rolling_Max_ActValue_Std_3', 'Rolling_Mean_ActValue_Std_3', 'Rolling_Median_ActValue_Std_3', 'Rolling_Stdev_ActValue_Std_3', 'Rolling_Min_ActValue_Sum_3', 'Rolling_Max_ActValue_Sum_3', 'Rolling_Mean_ActValue_Sum_3', 'Rolling_Median_ActValue_Sum_3', 'Rolling_Stdev_ActValue_Sum_3', 'Rolling_Min_ActMinutes_Min_3', 'Rolling_Max_ActMinutes_Min_3', 'Rolling_Mean_ActMinutes_Min_3', 'Rolling_Median_ActMinutes_Min_3', 'Rolling_Stdev_ActMinutes_Min_3', 'Rolling_Min_ActMinutes_Max_3', 'Rolling_Max_ActMinutes_Max_3', 'Rolling_Mean_ActMinutes_Max_3', 'Rolling_Median_ActMinutes_Max_3', 'Rolling_Stdev_ActMinutes_Max_3', 'Rolling_Min_ActMinutes_Mean_3', 'Rolling_Max_ActMinutes_Mean_3', 'Rolling_Mean_ActMinutes_Mean_3', 'Rolling_Median_ActMinutes_Mean_3', 'Rolling_Stdev_ActMinutes_Mean_3', 'Rolling_Min_ActMinutes_Median_3', 'Rolling_Max_ActMinutes_Median_3', 'Rolling_Mean_ActMinutes_Median_3', 'Rolling_Median_ActMinutes_Median_3', 'Rolling_Stdev_ActMinutes_Median_3', 'Rolling_Min_ActMinutes_Std_3', 'Rolling_Max_ActMinutes_Std_3', 'Rolling_Mean_ActMinutes_Std_3', 'Rolling_Median_ActMinutes_Std_3', 'Rolling_Stdev_ActMinutes_Std_3', 'Rolling_Min_ActMinutes_Sum_3', 'Rolling_Max_ActMinutes_Sum_3', 'Rolling_Mean_ActMinutes_Sum_3', 'Rolling_Median_ActMinutes_Sum_3', 'Rolling_Stdev_ActMinutes_Sum_3', 'Rolling_Min_Optimal_Own_Min_3', 'Rolling_Max_Optimal_Own_Min_3', 'Rolling_Mean_Optimal_Own_Min_3', 'Rolling_Median_Optimal_Own_Min_3', 'Rolling_Stdev_Optimal_Own_Min_3', 'Rolling_Min_Optimal_Own_Max_3', 'Rolling_Max_Optimal_Own_Max_3', 'Rolling_Mean_Optimal_Own_Max_3', 'Rolling_Median_Optimal_Own_Max_3', 'Rolling_Stdev_Optimal_Own_Max_3', 'Rolling_Min_Optimal_Own_Mean_3', 'Rolling_Max_Optimal_Own_Mean_3', 'Rolling_Mean_Optimal_Own_Mean_3', 'Rolling_Median_Optimal_Own_Mean_3', 'Rolling_Stdev_Optimal_Own_Mean_3', 'Rolling_Min_Optimal_Own_Median_3', 'Rolling_Max_Optimal_Own_Median_3', 'Rolling_Mean_Optimal_Own_Median_3', 'Rolling_Median_Optimal_Own_Median_3', 'Rolling_Stdev_Optimal_Own_Median_3', 'Rolling_Min_Optimal_Own_Std_3', 'Rolling_Max_Optimal_Own_Std_3', 'Rolling_Mean_Optimal_Own_Std_3', 'Rolling_Median_Optimal_Own_Std_3', 'Rolling_Stdev_Optimal_Own_Std_3', 'Rolling_Min_Optimal_Own_Sum_3', 'Rolling_Max_Optimal_Own_Sum_3', 'Rolling_Mean_Optimal_Own_Sum_3', 'Rolling_Median_Optimal_Own_Sum_3', 'Rolling_Stdev_Optimal_Own_Sum_3', 'Rolling_Min_ActScore_Min_5', 'Rolling_Max_ActScore_Min_5', 'Rolling_Mean_ActScore_Min_5', 'Rolling_Median_ActScore_Min_5', 'Rolling_Stdev_ActScore_Min_5', 'Rolling_Min_ActScore_Max_5', 'Rolling_Max_ActScore_Max_5', 'Rolling_Mean_ActScore_Max_5', 'Rolling_Median_ActScore_Max_5', 'Rolling_Stdev_ActScore_Max_5', 'Rolling_Min_ActScore_Mean_5', 'Rolling_Max_ActScore_Mean_5', 'Rolling_Mean_ActScore_Mean_5', 'Rolling_Median_ActScore_Mean_5', 'Rolling_Stdev_ActScore_Mean_5', 'Rolling_Min_ActScore_Median_5', 'Rolling_Max_ActScore_Median_5', 'Rolling_Mean_ActScore_Median_5', 'Rolling_Median_ActScore_Median_5', 'Rolling_Stdev_ActScore_Median_5', 'Rolling_Min_ActScore_Std_5', 'Rolling_Max_ActScore_Std_5', 'Rolling_Mean_ActScore_Std_5', 'Rolling_Median_ActScore_Std_5', 'Rolling_Stdev_ActScore_Std_5', 'Rolling_Min_ActScore_Sum_5', 'Rolling_Max_ActScore_Sum_5', 'Rolling_Mean_ActScore_Sum_5', 'Rolling_Median_ActScore_Sum_5', 'Rolling_Stdev_ActScore_Sum_5', 'Rolling_Min_ActValue_Min_5', 'Rolling_Max_ActValue_Min_5', 'Rolling_Mean_ActValue_Min_5', 'Rolling_Median_ActValue_Min_5', 'Rolling_Stdev_ActValue_Min_5', 'Rolling_Min_ActValue_Max_5', 'Rolling_Max_ActValue_Max_5', 'Rolling_Mean_ActValue_Max_5', 'Rolling_Median_ActValue_Max_5', 'Rolling_Stdev_ActValue_Max_5', 'Rolling_Min_ActValue_Mean_5', 'Rolling_Max_ActValue_Mean_5', 'Rolling_Mean_ActValue_Mean_5', 'Rolling_Median_ActValue_Mean_5', 'Rolling_Stdev_ActValue_Mean_5', 'Rolling_Min_ActValue_Median_5', 'Rolling_Max_ActValue_Median_5', 'Rolling_Mean_ActValue_Median_5', 'Rolling_Median_ActValue_Median_5', 'Rolling_Stdev_ActValue_Median_5', 'Rolling_Min_ActValue_Std_5', 'Rolling_Max_ActValue_Std_5', 'Rolling_Mean_ActValue_Std_5', 'Rolling_Median_ActValue_Std_5', 'Rolling_Stdev_ActValue_Std_5', 'Rolling_Min_ActValue_Sum_5', 'Rolling_Max_ActValue_Sum_5', 'Rolling_Mean_ActValue_Sum_5', 'Rolling_Median_ActValue_Sum_5', 'Rolling_Stdev_ActValue_Sum_5', 'Rolling_Min_ActMinutes_Min_5', 'Rolling_Max_ActMinutes_Min_5', 'Rolling_Mean_ActMinutes_Min_5', 'Rolling_Median_ActMinutes_Min_5', 'Rolling_Stdev_ActMinutes_Min_5', 'Rolling_Min_ActMinutes_Max_5', 'Rolling_Max_ActMinutes_Max_5', 'Rolling_Mean_ActMinutes_Max_5', 'Rolling_Median_ActMinutes_Max_5', 'Rolling_Stdev_ActMinutes_Max_5', 'Rolling_Min_ActMinutes_Mean_5', 'Rolling_Max_ActMinutes_Mean_5', 'Rolling_Mean_ActMinutes_Mean_5', 'Rolling_Median_ActMinutes_Mean_5', 'Rolling_Stdev_ActMinutes_Mean_5', 'Rolling_Min_ActMinutes_Median_5', 'Rolling_Max_ActMinutes_Median_5', 'Rolling_Mean_ActMinutes_Median_5', 'Rolling_Median_ActMinutes_Median_5', 'Rolling_Stdev_ActMinutes_Median_5', 'Rolling_Min_ActMinutes_Std_5', 'Rolling_Max_ActMinutes_Std_5', 'Rolling_Mean_ActMinutes_Std_5', 'Rolling_Median_ActMinutes_Std_5', 'Rolling_Stdev_ActMinutes_Std_5', 'Rolling_Min_ActMinutes_Sum_5', 'Rolling_Max_ActMinutes_Sum_5', 'Rolling_Mean_ActMinutes_Sum_5', 'Rolling_Median_ActMinutes_Sum_5', 'Rolling_Stdev_ActMinutes_Sum_5', 'Rolling_Min_Optimal_Own_Min_5', 'Rolling_Max_Optimal_Own_Min_5', 'Rolling_Mean_Optimal_Own_Min_5', 'Rolling_Median_Optimal_Own_Min_5', 'Rolling_Stdev_Optimal_Own_Min_5', 'Rolling_Min_Optimal_Own_Max_5', 'Rolling_Max_Optimal_Own_Max_5', 'Rolling_Mean_Optimal_Own_Max_5', 'Rolling_Median_Optimal_Own_Max_5', 'Rolling_Stdev_Optimal_Own_Max_5', 'Rolling_Min_Optimal_Own_Mean_5', 'Rolling_Max_Optimal_Own_Mean_5', 'Rolling_Mean_Optimal_Own_Mean_5', 'Rolling_Median_Optimal_Own_Mean_5', 'Rolling_Stdev_Optimal_Own_Mean_5', 'Rolling_Min_Optimal_Own_Median_5', 'Rolling_Max_Optimal_Own_Median_5', 'Rolling_Mean_Optimal_Own_Median_5', 'Rolling_Median_Optimal_Own_Median_5', 'Rolling_Stdev_Optimal_Own_Median_5', 'Rolling_Min_Optimal_Own_Std_5', 'Rolling_Max_Optimal_Own_Std_5', 'Rolling_Mean_Optimal_Own_Std_5', 'Rolling_Median_Optimal_Own_Std_5', 'Rolling_Stdev_Optimal_Own_Std_5', 'Rolling_Min_Optimal_Own_Sum_5', 'Rolling_Max_Optimal_Own_Sum_5', 'Rolling_Mean_Optimal_Own_Sum_5', 'Rolling_Median_Optimal_Own_Sum_5', 'Rolling_Stdev_Optimal_Own_Sum_5', 'Rolling_Min_ActScore_Min_8', 'Rolling_Max_ActScore_Min_8', 'Rolling_Mean_ActScore_Min_8', 'Rolling_Median_ActScore_Min_8', 'Rolling_Stdev_ActScore_Min_8', 'Rolling_Min_ActScore_Max_8', 'Rolling_Max_ActScore_Max_8', 'Rolling_Mean_ActScore_Max_8', 'Rolling_Median_ActScore_Max_8', 'Rolling_Stdev_ActScore_Max_8', 'Rolling_Min_ActScore_Mean_8', 'Rolling_Max_ActScore_Mean_8', 'Rolling_Mean_ActScore_Mean_8', 'Rolling_Median_ActScore_Mean_8', 'Rolling_Stdev_ActScore_Mean_8', 'Rolling_Min_ActScore_Median_8', 'Rolling_Max_ActScore_Median_8', 'Rolling_Mean_ActScore_Median_8', 'Rolling_Median_ActScore_Median_8', 'Rolling_Stdev_ActScore_Median_8', 'Rolling_Min_ActScore_Std_8', 'Rolling_Max_ActScore_Std_8', 'Rolling_Mean_ActScore_Std_8', 'Rolling_Median_ActScore_Std_8', 'Rolling_Stdev_ActScore_Std_8', 'Rolling_Min_ActScore_Sum_8', 'Rolling_Max_ActScore_Sum_8', 'Rolling_Mean_ActScore_Sum_8', 'Rolling_Median_ActScore_Sum_8', 'Rolling_Stdev_ActScore_Sum_8', 'Rolling_Min_ActValue_Min_8', 'Rolling_Max_ActValue_Min_8', 'Rolling_Mean_ActValue_Min_8', 'Rolling_Median_ActValue_Min_8', 'Rolling_Stdev_ActValue_Min_8', 'Rolling_Min_ActValue_Max_8', 'Rolling_Max_ActValue_Max_8', 'Rolling_Mean_ActValue_Max_8', 'Rolling_Median_ActValue_Max_8', 'Rolling_Stdev_ActValue_Max_8', 'Rolling_Min_ActValue_Mean_8', 'Rolling_Max_ActValue_Mean_8', 'Rolling_Mean_ActValue_Mean_8', 'Rolling_Median_ActValue_Mean_8', 'Rolling_Stdev_ActValue_Mean_8', 'Rolling_Min_ActValue_Median_8', 'Rolling_Max_ActValue_Median_8', 'Rolling_Mean_ActValue_Median_8', 'Rolling_Median_ActValue_Median_8', 'Rolling_Stdev_ActValue_Median_8', 'Rolling_Min_ActValue_Std_8', 'Rolling_Max_ActValue_Std_8', 'Rolling_Mean_ActValue_Std_8', 'Rolling_Median_ActValue_Std_8', 'Rolling_Stdev_ActValue_Std_8', 'Rolling_Min_ActValue_Sum_8', 'Rolling_Max_ActValue_Sum_8', 'Rolling_Mean_ActValue_Sum_8', 'Rolling_Median_ActValue_Sum_8', 'Rolling_Stdev_ActValue_Sum_8', 'Rolling_Min_ActMinutes_Min_8', 'Rolling_Max_ActMinutes_Min_8', 'Rolling_Mean_ActMinutes_Min_8', 'Rolling_Median_ActMinutes_Min_8', 'Rolling_Stdev_ActMinutes_Min_8', 'Rolling_Min_ActMinutes_Max_8', 'Rolling_Max_ActMinutes_Max_8', 'Rolling_Mean_ActMinutes_Max_8', 'Rolling_Median_ActMinutes_Max_8', 'Rolling_Stdev_ActMinutes_Max_8', 'Rolling_Min_ActMinutes_Mean_8', 'Rolling_Max_ActMinutes_Mean_8', 'Rolling_Mean_ActMinutes_Mean_8', 'Rolling_Median_ActMinutes_Mean_8', 'Rolling_Stdev_ActMinutes_Mean_8', 'Rolling_Min_ActMinutes_Median_8', 'Rolling_Max_ActMinutes_Median_8', 'Rolling_Mean_ActMinutes_Median_8', 'Rolling_Median_ActMinutes_Median_8', 'Rolling_Stdev_ActMinutes_Median_8', 'Rolling_Min_ActMinutes_Std_8', 'Rolling_Max_ActMinutes_Std_8', 'Rolling_Mean_ActMinutes_Std_8', 'Rolling_Median_ActMinutes_Std_8', 'Rolling_Stdev_ActMinutes_Std_8', 'Rolling_Min_ActMinutes_Sum_8', 'Rolling_Max_ActMinutes_Sum_8', 'Rolling_Mean_ActMinutes_Sum_8', 'Rolling_Median_ActMinutes_Sum_8', 'Rolling_Stdev_ActMinutes_Sum_8', 'Rolling_Min_Optimal_Own_Min_8', 'Rolling_Max_Optimal_Own_Min_8', 'Rolling_Mean_Optimal_Own_Min_8', 'Rolling_Median_Optimal_Own_Min_8', 'Rolling_Stdev_Optimal_Own_Min_8', 'Rolling_Min_Optimal_Own_Max_8', 'Rolling_Max_Optimal_Own_Max_8', 'Rolling_Mean_Optimal_Own_Max_8', 'Rolling_Median_Optimal_Own_Max_8', 'Rolling_Stdev_Optimal_Own_Max_8', 'Rolling_Min_Optimal_Own_Mean_8', 'Rolling_Max_Optimal_Own_Mean_8', 'Rolling_Mean_Optimal_Own_Mean_8', 'Rolling_Median_Optimal_Own_Mean_8', 'Rolling_Stdev_Optimal_Own_Mean_8', 'Rolling_Min_Optimal_Own_Median_8', 'Rolling_Max_Optimal_Own_Median_8', 'Rolling_Mean_Optimal_Own_Median_8', 'Rolling_Median_Optimal_Own_Median_8', 'Rolling_Stdev_Optimal_Own_Median_8', 'Rolling_Min_Optimal_Own_Std_8', 'Rolling_Max_Optimal_Own_Std_8', 'Rolling_Mean_Optimal_Own_Std_8', 'Rolling_Median_Optimal_Own_Std_8', 'Rolling_Stdev_Optimal_Own_Std_8', 'Rolling_Min_Optimal_Own_Sum_8', 'Rolling_Max_Optimal_Own_Sum_8', 'Rolling_Mean_Optimal_Own_Sum_8', 'Rolling_Median_Optimal_Own_Sum_8', 'Rolling_Stdev_Optimal_Own_Sum_8', 'Rolling_Min_ActScore_Min_13', 'Rolling_Max_ActScore_Min_13', 'Rolling_Mean_ActScore_Min_13', 'Rolling_Median_ActScore_Min_13', 'Rolling_Stdev_ActScore_Min_13', 'Rolling_Min_ActScore_Max_13', 'Rolling_Max_ActScore_Max_13', 'Rolling_Mean_ActScore_Max_13', 'Rolling_Median_ActScore_Max_13', 'Rolling_Stdev_ActScore_Max_13', 'Rolling_Min_ActScore_Mean_13', 'Rolling_Max_ActScore_Mean_13', 'Rolling_Mean_ActScore_Mean_13', 'Rolling_Median_ActScore_Mean_13', 'Rolling_Stdev_ActScore_Mean_13', 'Rolling_Min_ActScore_Median_13', 'Rolling_Max_ActScore_Median_13', 'Rolling_Mean_ActScore_Median_13', 'Rolling_Median_ActScore_Median_13', 'Rolling_Stdev_ActScore_Median_13', 'Rolling_Min_ActScore_Std_13', 'Rolling_Max_ActScore_Std_13', 'Rolling_Mean_ActScore_Std_13', 'Rolling_Median_ActScore_Std_13', 'Rolling_Stdev_ActScore_Std_13', 'Rolling_Min_ActScore_Sum_13', 'Rolling_Max_ActScore_Sum_13', 'Rolling_Mean_ActScore_Sum_13', 'Rolling_Median_ActScore_Sum_13', 'Rolling_Stdev_ActScore_Sum_13', 'Rolling_Min_ActValue_Min_13', 'Rolling_Max_ActValue_Min_13', 'Rolling_Mean_ActValue_Min_13', 'Rolling_Median_ActValue_Min_13', 'Rolling_Stdev_ActValue_Min_13', 'Rolling_Min_ActValue_Max_13', 'Rolling_Max_ActValue_Max_13', 'Rolling_Mean_ActValue_Max_13', 'Rolling_Median_ActValue_Max_13', 'Rolling_Stdev_ActValue_Max_13', 'Rolling_Min_ActValue_Mean_13', 'Rolling_Max_ActValue_Mean_13', 'Rolling_Mean_ActValue_Mean_13', 'Rolling_Median_ActValue_Mean_13', 'Rolling_Stdev_ActValue_Mean_13', 'Rolling_Min_ActValue_Median_13', 'Rolling_Max_ActValue_Median_13', 'Rolling_Mean_ActValue_Median_13', 'Rolling_Median_ActValue_Median_13', 'Rolling_Stdev_ActValue_Median_13', 'Rolling_Min_ActValue_Std_13', 'Rolling_Max_ActValue_Std_13', 'Rolling_Mean_ActValue_Std_13', 'Rolling_Median_ActValue_Std_13', 'Rolling_Stdev_ActValue_Std_13', 'Rolling_Min_ActValue_Sum_13', 'Rolling_Max_ActValue_Sum_13', 'Rolling_Mean_ActValue_Sum_13', 'Rolling_Median_ActValue_Sum_13', 'Rolling_Stdev_ActValue_Sum_13', 'Rolling_Min_ActMinutes_Min_13', 'Rolling_Max_ActMinutes_Min_13', 'Rolling_Mean_ActMinutes_Min_13', 'Rolling_Median_ActMinutes_Min_13', 'Rolling_Stdev_ActMinutes_Min_13', 'Rolling_Min_ActMinutes_Max_13', 'Rolling_Max_ActMinutes_Max_13', 'Rolling_Mean_ActMinutes_Max_13', 'Rolling_Median_ActMinutes_Max_13', 'Rolling_Stdev_ActMinutes_Max_13', 'Rolling_Min_ActMinutes_Mean_13', 'Rolling_Max_ActMinutes_Mean_13', 'Rolling_Mean_ActMinutes_Mean_13', 'Rolling_Median_ActMinutes_Mean_13', 'Rolling_Stdev_ActMinutes_Mean_13', 'Rolling_Min_ActMinutes_Median_13', 'Rolling_Max_ActMinutes_Median_13', 'Rolling_Mean_ActMinutes_Median_13', 'Rolling_Median_ActMinutes_Median_13', 'Rolling_Stdev_ActMinutes_Median_13', 'Rolling_Min_ActMinutes_Std_13', 'Rolling_Max_ActMinutes_Std_13', 'Rolling_Mean_ActMinutes_Std_13', 'Rolling_Median_ActMinutes_Std_13', 'Rolling_Stdev_ActMinutes_Std_13', 'Rolling_Min_ActMinutes_Sum_13', 'Rolling_Max_ActMinutes_Sum_13', 'Rolling_Mean_ActMinutes_Sum_13', 'Rolling_Median_ActMinutes_Sum_13', 'Rolling_Stdev_ActMinutes_Sum_13', 'Rolling_Min_Optimal_Own_Min_13', 'Rolling_Max_Optimal_Own_Min_13', 'Rolling_Mean_Optimal_Own_Min_13', 'Rolling_Median_Optimal_Own_Min_13', 'Rolling_Stdev_Optimal_Own_Min_13', 'Rolling_Min_Optimal_Own_Max_13', 'Rolling_Max_Optimal_Own_Max_13', 'Rolling_Mean_Optimal_Own_Max_13', 'Rolling_Median_Optimal_Own_Max_13', 'Rolling_Stdev_Optimal_Own_Max_13', 'Rolling_Min_Optimal_Own_Mean_13', 'Rolling_Max_Optimal_Own_Mean_13', 'Rolling_Mean_Optimal_Own_Mean_13', 'Rolling_Median_Optimal_Own_Mean_13', 'Rolling_Stdev_Optimal_Own_Mean_13', 'Rolling_Min_Optimal_Own_Median_13', 'Rolling_Max_Optimal_Own_Median_13', 'Rolling_Mean_Optimal_Own_Median_13', 'Rolling_Median_Optimal_Own_Median_13', 'Rolling_Stdev_Optimal_Own_Median_13', 'Rolling_Min_Optimal_Own_Std_13', 'Rolling_Max_Optimal_Own_Std_13', 'Rolling_Mean_Optimal_Own_Std_13', 'Rolling_Median_Optimal_Own_Std_13', 'Rolling_Stdev_Optimal_Own_Std_13', 'Rolling_Min_Optimal_Own_Sum_13', 'Rolling_Max_Optimal_Own_Sum_13', 'Rolling_Mean_Optimal_Own_Sum_13', 'Rolling_Median_Optimal_Own_Sum_13', 'Rolling_Stdev_Optimal_Own_Sum_13', 'Rolling_Min_ActScore_Min_21', 'Rolling_Max_ActScore_Min_21', 'Rolling_Mean_ActScore_Min_21', 'Rolling_Median_ActScore_Min_21', 'Rolling_Stdev_ActScore_Min_21', 'Rolling_Min_ActScore_Max_21', 'Rolling_Max_ActScore_Max_21', 'Rolling_Mean_ActScore_Max_21', 'Rolling_Median_ActScore_Max_21', 'Rolling_Stdev_ActScore_Max_21', 'Rolling_Min_ActScore_Mean_21', 'Rolling_Max_ActScore_Mean_21', 'Rolling_Mean_ActScore_Mean_21', 'Rolling_Median_ActScore_Mean_21', 'Rolling_Stdev_ActScore_Mean_21', 'Rolling_Min_ActScore_Median_21', 'Rolling_Max_ActScore_Median_21', 'Rolling_Mean_ActScore_Median_21', 'Rolling_Median_ActScore_Median_21', 'Rolling_Stdev_ActScore_Median_21', 'Rolling_Min_ActScore_Std_21', 'Rolling_Max_ActScore_Std_21', 'Rolling_Mean_ActScore_Std_21', 'Rolling_Median_ActScore_Std_21', 'Rolling_Stdev_ActScore_Std_21', 'Rolling_Min_ActScore_Sum_21', 'Rolling_Max_ActScore_Sum_21', 'Rolling_Mean_ActScore_Sum_21', 'Rolling_Median_ActScore_Sum_21', 'Rolling_Stdev_ActScore_Sum_21', 'Rolling_Min_ActValue_Min_21', 'Rolling_Max_ActValue_Min_21', 'Rolling_Mean_ActValue_Min_21', 'Rolling_Median_ActValue_Min_21', 'Rolling_Stdev_ActValue_Min_21', 'Rolling_Min_ActValue_Max_21', 'Rolling_Max_ActValue_Max_21', 'Rolling_Mean_ActValue_Max_21', 'Rolling_Median_ActValue_Max_21', 'Rolling_Stdev_ActValue_Max_21', 'Rolling_Min_ActValue_Mean_21', 'Rolling_Max_ActValue_Mean_21', 'Rolling_Mean_ActValue_Mean_21', 'Rolling_Median_ActValue_Mean_21', 'Rolling_Stdev_ActValue_Mean_21', 'Rolling_Min_ActValue_Median_21', 'Rolling_Max_ActValue_Median_21', 'Rolling_Mean_ActValue_Median_21', 'Rolling_Median_ActValue_Median_21', 'Rolling_Stdev_ActValue_Median_21', 'Rolling_Min_ActValue_Std_21', 'Rolling_Max_ActValue_Std_21', 'Rolling_Mean_ActValue_Std_21', 'Rolling_Median_ActValue_Std_21', 'Rolling_Stdev_ActValue_Std_21', 'Rolling_Min_ActValue_Sum_21', 'Rolling_Max_ActValue_Sum_21', 'Rolling_Mean_ActValue_Sum_21', 'Rolling_Median_ActValue_Sum_21', 'Rolling_Stdev_ActValue_Sum_21', 'Rolling_Min_ActMinutes_Min_21', 'Rolling_Max_ActMinutes_Min_21', 'Rolling_Mean_ActMinutes_Min_21', 'Rolling_Median_ActMinutes_Min_21', 'Rolling_Stdev_ActMinutes_Min_21', 'Rolling_Min_ActMinutes_Max_21', 'Rolling_Max_ActMinutes_Max_21', 'Rolling_Mean_ActMinutes_Max_21', 'Rolling_Median_ActMinutes_Max_21', 'Rolling_Stdev_ActMinutes_Max_21', 'Rolling_Min_ActMinutes_Mean_21', 'Rolling_Max_ActMinutes_Mean_21', 'Rolling_Mean_ActMinutes_Mean_21', 'Rolling_Median_ActMinutes_Mean_21', 'Rolling_Stdev_ActMinutes_Mean_21', 'Rolling_Min_ActMinutes_Median_21', 'Rolling_Max_ActMinutes_Median_21', 'Rolling_Mean_ActMinutes_Median_21', 'Rolling_Median_ActMinutes_Median_21', 'Rolling_Stdev_ActMinutes_Median_21', 'Rolling_Min_ActMinutes_Std_21', 'Rolling_Max_ActMinutes_Std_21', 'Rolling_Mean_ActMinutes_Std_21', 'Rolling_Median_ActMinutes_Std_21', 'Rolling_Stdev_ActMinutes_Std_21', 'Rolling_Min_ActMinutes_Sum_21', 'Rolling_Max_ActMinutes_Sum_21', 'Rolling_Mean_ActMinutes_Sum_21', 'Rolling_Median_ActMinutes_Sum_21', 'Rolling_Stdev_ActMinutes_Sum_21', 'Rolling_Min_Optimal_Own_Min_21', 'Rolling_Max_Optimal_Own_Min_21', 'Rolling_Mean_Optimal_Own_Min_21', 'Rolling_Median_Optimal_Own_Min_21', 'Rolling_Stdev_Optimal_Own_Min_21', 'Rolling_Min_Optimal_Own_Max_21', 'Rolling_Max_Optimal_Own_Max_21', 'Rolling_Mean_Optimal_Own_Max_21', 'Rolling_Median_Optimal_Own_Max_21', 'Rolling_Stdev_Optimal_Own_Max_21', 'Rolling_Min_Optimal_Own_Mean_21', 'Rolling_Max_Optimal_Own_Mean_21', 'Rolling_Mean_Optimal_Own_Mean_21', 'Rolling_Median_Optimal_Own_Mean_21', 'Rolling_Stdev_Optimal_Own_Mean_21', 'Rolling_Min_Optimal_Own_Median_21', 'Rolling_Max_Optimal_Own_Median_21', 'Rolling_Mean_Optimal_Own_Median_21', 'Rolling_Median_Optimal_Own_Median_21', 'Rolling_Stdev_Optimal_Own_Median_21', 'Rolling_Min_Optimal_Own_Std_21', 'Rolling_Max_Optimal_Own_Std_21', 'Rolling_Mean_Optimal_Own_Std_21', 'Rolling_Median_Optimal_Own_Std_21', 'Rolling_Stdev_Optimal_Own_Std_21', 'Rolling_Min_Optimal_Own_Sum_21', 'Rolling_Max_Optimal_Own_Sum_21', 'Rolling_Mean_Optimal_Own_Sum_21', 'Rolling_Median_Optimal_Own_Sum_21', 'Rolling_Stdev_Optimal_Own_Sum_21', 'Rolling_Min_ActScore_Min_34', 'Rolling_Max_ActScore_Min_34', 'Rolling_Mean_ActScore_Min_34', 'Rolling_Median_ActScore_Min_34', 'Rolling_Stdev_ActScore_Min_34', 'Rolling_Min_ActScore_Max_34', 'Rolling_Max_ActScore_Max_34', 'Rolling_Mean_ActScore_Max_34', 'Rolling_Median_ActScore_Max_34', 'Rolling_Stdev_ActScore_Max_34', 'Rolling_Min_ActScore_Mean_34', 'Rolling_Max_ActScore_Mean_34', 'Rolling_Mean_ActScore_Mean_34', 'Rolling_Median_ActScore_Mean_34', 'Rolling_Stdev_ActScore_Mean_34', 'Rolling_Min_ActScore_Median_34', 'Rolling_Max_ActScore_Median_34', 'Rolling_Mean_ActScore_Median_34', 'Rolling_Median_ActScore_Median_34', 'Rolling_Stdev_ActScore_Median_34', 'Rolling_Min_ActScore_Std_34', 'Rolling_Max_ActScore_Std_34', 'Rolling_Mean_ActScore_Std_34', 'Rolling_Median_ActScore_Std_34', 'Rolling_Stdev_ActScore_Std_34', 'Rolling_Min_ActScore_Sum_34', 'Rolling_Max_ActScore_Sum_34', 'Rolling_Mean_ActScore_Sum_34', 'Rolling_Median_ActScore_Sum_34', 'Rolling_Stdev_ActScore_Sum_34', 'Rolling_Min_ActValue_Min_34', 'Rolling_Max_ActValue_Min_34', 'Rolling_Mean_ActValue_Min_34', 'Rolling_Median_ActValue_Min_34', 'Rolling_Stdev_ActValue_Min_34', 'Rolling_Min_ActValue_Max_34', 'Rolling_Max_ActValue_Max_34', 'Rolling_Mean_ActValue_Max_34', 'Rolling_Median_ActValue_Max_34', 'Rolling_Stdev_ActValue_Max_34', 'Rolling_Min_ActValue_Mean_34', 'Rolling_Max_ActValue_Mean_34', 'Rolling_Mean_ActValue_Mean_34', 'Rolling_Median_ActValue_Mean_34', 'Rolling_Stdev_ActValue_Mean_34', 'Rolling_Min_ActValue_Median_34', 'Rolling_Max_ActValue_Median_34', 'Rolling_Mean_ActValue_Median_34', 'Rolling_Median_ActValue_Median_34', 'Rolling_Stdev_ActValue_Median_34', 'Rolling_Min_ActValue_Std_34', 'Rolling_Max_ActValue_Std_34', 'Rolling_Mean_ActValue_Std_34', 'Rolling_Median_ActValue_Std_34', 'Rolling_Stdev_ActValue_Std_34', 'Rolling_Min_ActValue_Sum_34', 'Rolling_Max_ActValue_Sum_34', 'Rolling_Mean_ActValue_Sum_34', 'Rolling_Median_ActValue_Sum_34', 'Rolling_Stdev_ActValue_Sum_34', 'Rolling_Min_ActMinutes_Min_34', 'Rolling_Max_ActMinutes_Min_34', 'Rolling_Mean_ActMinutes_Min_34', 'Rolling_Median_ActMinutes_Min_34', 'Rolling_Stdev_ActMinutes_Min_34', 'Rolling_Min_ActMinutes_Max_34', 'Rolling_Max_ActMinutes_Max_34', 'Rolling_Mean_ActMinutes_Max_34', 'Rolling_Median_ActMinutes_Max_34', 'Rolling_Stdev_ActMinutes_Max_34', 'Rolling_Min_ActMinutes_Mean_34', 'Rolling_Max_ActMinutes_Mean_34', 'Rolling_Mean_ActMinutes_Mean_34', 'Rolling_Median_ActMinutes_Mean_34', 'Rolling_Stdev_ActMinutes_Mean_34', 'Rolling_Min_ActMinutes_Median_34', 'Rolling_Max_ActMinutes_Median_34', 'Rolling_Mean_ActMinutes_Median_34', 'Rolling_Median_ActMinutes_Median_34', 'Rolling_Stdev_ActMinutes_Median_34', 'Rolling_Min_ActMinutes_Std_34', 'Rolling_Max_ActMinutes_Std_34', 'Rolling_Mean_ActMinutes_Std_34', 'Rolling_Median_ActMinutes_Std_34', 'Rolling_Stdev_ActMinutes_Std_34', 'Rolling_Min_ActMinutes_Sum_34', 'Rolling_Max_ActMinutes_Sum_34', 'Rolling_Mean_ActMinutes_Sum_34', 'Rolling_Median_ActMinutes_Sum_34', 'Rolling_Stdev_ActMinutes_Sum_34', 'Rolling_Min_Optimal_Own_Min_34', 'Rolling_Max_Optimal_Own_Min_34', 'Rolling_Mean_Optimal_Own_Min_34', 'Rolling_Median_Optimal_Own_Min_34', 'Rolling_Stdev_Optimal_Own_Min_34', 'Rolling_Min_Optimal_Own_Max_34', 'Rolling_Max_Optimal_Own_Max_34', 'Rolling_Mean_Optimal_Own_Max_34', 'Rolling_Median_Optimal_Own_Max_34', 'Rolling_Stdev_Optimal_Own_Max_34', 'Rolling_Min_Optimal_Own_Mean_34', 'Rolling_Max_Optimal_Own_Mean_34', 'Rolling_Mean_Optimal_Own_Mean_34', 'Rolling_Median_Optimal_Own_Mean_34', 'Rolling_Stdev_Optimal_Own_Mean_34', 'Rolling_Min_Optimal_Own_Median_34', 'Rolling_Max_Optimal_Own_Median_34', 'Rolling_Mean_Optimal_Own_Median_34', 'Rolling_Median_Optimal_Own_Median_34', 'Rolling_Stdev_Optimal_Own_Median_34', 'Rolling_Min_Optimal_Own_Std_34', 'Rolling_Max_Optimal_Own_Std_34', 'Rolling_Mean_Optimal_Own_Std_34', 'Rolling_Median_Optimal_Own_Std_34', 'Rolling_Stdev_Optimal_Own_Std_34', 'Rolling_Min_Optimal_Own_Sum_34', 'Rolling_Max_Optimal_Own_Sum_34', 'Rolling_Mean_Optimal_Own_Sum_34', 'Rolling_Median_Optimal_Own_Sum_34', 'Rolling_Stdev_Optimal_Own_Sum_34', 'Rolling_Min_ActScore_Min_55', 'Rolling_Max_ActScore_Min_55', 'Rolling_Mean_ActScore_Min_55', 'Rolling_Median_ActScore_Min_55', 'Rolling_Stdev_ActScore_Min_55', 'Rolling_Min_ActScore_Max_55', 'Rolling_Max_ActScore_Max_55', 'Rolling_Mean_ActScore_Max_55', 'Rolling_Median_ActScore_Max_55', 'Rolling_Stdev_ActScore_Max_55', 'Rolling_Min_ActScore_Mean_55', 'Rolling_Max_ActScore_Mean_55', 'Rolling_Mean_ActScore_Mean_55', 'Rolling_Median_ActScore_Mean_55', 'Rolling_Stdev_ActScore_Mean_55', 'Rolling_Min_ActScore_Median_55', 'Rolling_Max_ActScore_Median_55', 'Rolling_Mean_ActScore_Median_55', 'Rolling_Median_ActScore_Median_55', 'Rolling_Stdev_ActScore_Median_55', 'Rolling_Min_ActScore_Std_55', 'Rolling_Max_ActScore_Std_55', 'Rolling_Mean_ActScore_Std_55', 'Rolling_Median_ActScore_Std_55', 'Rolling_Stdev_ActScore_Std_55', 'Rolling_Min_ActScore_Sum_55', 'Rolling_Max_ActScore_Sum_55', 'Rolling_Mean_ActScore_Sum_55', 'Rolling_Median_ActScore_Sum_55', 'Rolling_Stdev_ActScore_Sum_55', 'Rolling_Min_ActValue_Min_55', 'Rolling_Max_ActValue_Min_55', 'Rolling_Mean_ActValue_Min_55', 'Rolling_Median_ActValue_Min_55', 'Rolling_Stdev_ActValue_Min_55', 'Rolling_Min_ActValue_Max_55', 'Rolling_Max_ActValue_Max_55', 'Rolling_Mean_ActValue_Max_55', 'Rolling_Median_ActValue_Max_55', 'Rolling_Stdev_ActValue_Max_55', 'Rolling_Min_ActValue_Mean_55', 'Rolling_Max_ActValue_Mean_55', 'Rolling_Mean_ActValue_Mean_55', 'Rolling_Median_ActValue_Mean_55', 'Rolling_Stdev_ActValue_Mean_55', 'Rolling_Min_ActValue_Median_55', 'Rolling_Max_ActValue_Median_55', 'Rolling_Mean_ActValue_Median_55', 'Rolling_Median_ActValue_Median_55', 'Rolling_Stdev_ActValue_Median_55', 'Rolling_Min_ActValue_Std_55', 'Rolling_Max_ActValue_Std_55', 'Rolling_Mean_ActValue_Std_55', 'Rolling_Median_ActValue_Std_55', 'Rolling_Stdev_ActValue_Std_55', 'Rolling_Min_ActValue_Sum_55', 'Rolling_Max_ActValue_Sum_55', 'Rolling_Mean_ActValue_Sum_55', 'Rolling_Median_ActValue_Sum_55', 'Rolling_Stdev_ActValue_Sum_55', 'Rolling_Min_ActMinutes_Min_55', 'Rolling_Max_ActMinutes_Min_55', 'Rolling_Mean_ActMinutes_Min_55', 'Rolling_Median_ActMinutes_Min_55', 'Rolling_Stdev_ActMinutes_Min_55', 'Rolling_Min_ActMinutes_Max_55', 'Rolling_Max_ActMinutes_Max_55', 'Rolling_Mean_ActMinutes_Max_55', 'Rolling_Median_ActMinutes_Max_55', 'Rolling_Stdev_ActMinutes_Max_55', 'Rolling_Min_ActMinutes_Mean_55', 'Rolling_Max_ActMinutes_Mean_55', 'Rolling_Mean_ActMinutes_Mean_55', 'Rolling_Median_ActMinutes_Mean_55', 'Rolling_Stdev_ActMinutes_Mean_55', 'Rolling_Min_ActMinutes_Median_55', 'Rolling_Max_ActMinutes_Median_55', 'Rolling_Mean_ActMinutes_Median_55', 'Rolling_Median_ActMinutes_Median_55', 'Rolling_Stdev_ActMinutes_Median_55', 'Rolling_Min_ActMinutes_Std_55', 'Rolling_Max_ActMinutes_Std_55', 'Rolling_Mean_ActMinutes_Std_55', 'Rolling_Median_ActMinutes_Std_55', 'Rolling_Stdev_ActMinutes_Std_55', 'Rolling_Min_ActMinutes_Sum_55', 'Rolling_Max_ActMinutes_Sum_55', 'Rolling_Mean_ActMinutes_Sum_55', 'Rolling_Median_ActMinutes_Sum_55', 'Rolling_Stdev_ActMinutes_Sum_55', 'Rolling_Min_Optimal_Own_Min_55', 'Rolling_Max_Optimal_Own_Min_55', 'Rolling_Mean_Optimal_Own_Min_55', 'Rolling_Median_Optimal_Own_Min_55', 'Rolling_Stdev_Optimal_Own_Min_55', 'Rolling_Min_Optimal_Own_Max_55', 'Rolling_Max_Optimal_Own_Max_55', 'Rolling_Mean_Optimal_Own_Max_55', 'Rolling_Median_Optimal_Own_Max_55', 'Rolling_Stdev_Optimal_Own_Max_55', 'Rolling_Min_Optimal_Own_Mean_55', 'Rolling_Max_Optimal_Own_Mean_55', 'Rolling_Mean_Optimal_Own_Mean_55', 'Rolling_Median_Optimal_Own_Mean_55', 'Rolling_Stdev_Optimal_Own_Mean_55', 'Rolling_Min_Optimal_Own_Median_55', 'Rolling_Max_Optimal_Own_Median_55', 'Rolling_Mean_Optimal_Own_Median_55', 'Rolling_Median_Optimal_Own_Median_55', 'Rolling_Stdev_Optimal_Own_Median_55', 'Rolling_Min_Optimal_Own_Std_55', 'Rolling_Max_Optimal_Own_Std_55', 'Rolling_Mean_Optimal_Own_Std_55', 'Rolling_Median_Optimal_Own_Std_55', 'Rolling_Stdev_Optimal_Own_Std_55', 'Rolling_Min_Optimal_Own_Sum_55', 'Rolling_Max_Optimal_Own_Sum_55', 'Rolling_Mean_Optimal_Own_Sum_55', 'Rolling_Median_Optimal_Own_Sum_55', 'Rolling_Stdev_Optimal_Own_Sum_55', 'Slate_Own_Gap', 'Last_Game_ActScore', 'Last_3_Games_Mean_ActScore', 'Last_3_Games_Std_ActScore', 'Last_5_Games_Mean_ActScore', 'Last_5_Games_Std_ActScore', 'Last_8_Games_Mean_ActScore', 'Last_8_Games_Std_ActScore', 'Last_13_Games_Mean_ActScore', 'Last_13_Games_Std_ActScore', 'Last_21_Games_Mean_ActScore', 'Last_21_Games_Std_ActScore', 'Last_34_Games_Mean_ActScore', 'Last_34_Games_Std_ActScore', 'Last_55_Games_Mean_ActScore', 'Last_55_Games_Std_ActScore', 'Last_Game_Optimal_Own', 'Last_3_Games_Mean_Optimal_Own', 'Last_3_Games_Std_Optimal_Own', 'Last_5_Games_Mean_Optimal_Own', 'Last_5_Games_Std_Optimal_Own', 'Last_8_Games_Mean_Optimal_Own', 'Last_8_Games_Std_Optimal_Own', 'Last_13_Games_Mean_Optimal_Own', 'Last_13_Games_Std_Optimal_Own', 'Last_21_Games_Mean_Optimal_Own', 'Last_21_Games_Std_Optimal_Own', 'Last_34_Games_Mean_Optimal_Own', 'Last_34_Games_Std_Optimal_Own', 'Last_55_Games_Mean_Optimal_Own', 'Last_55_Games_Std_Optimal_Own', 'Last_Game_Projected_Own', 'Last_3_Games_Mean_Projected_Own', 'Last_3_Games_Std_Projected_Own', 'Last_5_Games_Mean_Projected_Own', 'Last_5_Games_Std_Projected_Own', 'Last_8_Games_Mean_Projected_Own', 'Last_8_Games_Std_Projected_Own', 'Last_13_Games_Mean_Projected_Own', 'Last_13_Games_Std_Projected_Own', 'Last_21_Games_Mean_Projected_Own', 'Last_21_Games_Std_Projected_Own', 'Last_34_Games_Mean_Projected_Own', 'Last_34_Games_Std_Projected_Own', 'Last_55_Games_Mean_Projected_Own', 'Last_55_Games_Std_Projected_Own', 'Last_Game_FPs', 'Last_3_Games_Mean_FPs', 'Last_3_Games_Std_FPs', 'Last_5_Games_Mean_FPs', 'Last_5_Games_Std_FPs', 'Last_8_Games_Mean_FPs', 'Last_8_Games_Std_FPs', 'Last_13_Games_Mean_FPs', 'Last_13_Games_Std_FPs', 'Last_21_Games_Mean_FPs', 'Last_21_Games_Std_FPs', 'Last_34_Games_Mean_FPs', 'Last_34_Games_Std_FPs', 'Last_55_Games_Mean_FPs', 'Last_55_Games_Std_FPs', 'Last_Game_USG', 'Last_3_Games_Mean_USG', 'Last_3_Games_Std_USG', 'Last_5_Games_Mean_USG', 'Last_5_Games_Std_USG', 'Last_8_Games_Mean_USG', 'Last_8_Games_Std_USG', 'Last_13_Games_Mean_USG', 'Last_13_Games_Std_USG', 'Last_21_Games_Mean_USG', 'Last_21_Games_Std_USG', 'Last_34_Games_Mean_USG', 'Last_34_Games_Std_USG', 'Last_55_Games_Mean_USG', 'Last_55_Games_Std_USG', 'Last_Game_Proj_Mins', 'Last_3_Games_Mean_Proj_Mins', 'Last_3_Games_Std_Proj_Mins', 'Last_5_Games_Mean_Proj_Mins', 'Last_5_Games_Std_Proj_Mins', 'Last_8_Games_Mean_Proj_Mins', 'Last_8_Games_Std_Proj_Mins', 'Last_13_Games_Mean_Proj_Mins', 'Last_13_Games_Std_Proj_Mins', 'Last_21_Games_Mean_Proj_Mins', 'Last_21_Games_Std_Proj_Mins', 'Last_34_Games_Mean_Proj_Mins', 'Last_34_Games_Std_Proj_Mins', 'Last_55_Games_Mean_Proj_Mins', 'Last_55_Games_Std_Proj_Mins', 'Last_Game_FGA', 'Last_3_Games_Mean_FGA', 'Last_3_Games_Std_FGA', 'Last_5_Games_Mean_FGA', 'Last_5_Games_Std_FGA', 'Last_8_Games_Mean_FGA', 'Last_8_Games_Std_FGA', 'Last_13_Games_Mean_FGA', 'Last_13_Games_Std_FGA', 'Last_21_Games_Mean_FGA', 'Last_21_Games_Std_FGA', 'Last_34_Games_Mean_FGA', 'Last_34_Games_Std_FGA', 'Last_55_Games_Mean_FGA', 'Last_55_Games_Std_FGA', 'Last_Game_Ast', 'Last_3_Games_Mean_Ast', 'Last_3_Games_Std_Ast', 'Last_5_Games_Mean_Ast', 'Last_5_Games_Std_Ast', 'Last_8_Games_Mean_Ast', 'Last_8_Games_Std_Ast', 'Last_13_Games_Mean_Ast', 'Last_13_Games_Std_Ast', 'Last_21_Games_Mean_Ast', 'Last_21_Games_Std_Ast', 'Last_34_Games_Mean_Ast', 'Last_34_Games_Std_Ast', 'Last_55_Games_Mean_Ast', 'Last_55_Games_Std_Ast', 'Last_Game_Reb', 'Last_3_Games_Mean_Reb', 'Last_3_Games_Std_Reb', 'Last_5_Games_Mean_Reb', 'Last_5_Games_Std_Reb', 'Last_8_Games_Mean_Reb', 'Last_8_Games_Std_Reb', 'Last_13_Games_Mean_Reb', 'Last_13_Games_Std_Reb', 'Last_21_Games_Mean_Reb', 'Last_21_Games_Std_Reb', 'Last_34_Games_Mean_Reb', 'Last_34_Games_Std_Reb', 'Last_55_Games_Mean_Reb', 'Last_55_Games_Std_Reb', 'Player_Rolling_3_Salary_Mean', 'Player_Rolling_3_Salary_Std', 'Player_Rolling_3_Salary_Min', 'Player_Rolling_3_Salary_Max', 'Player_Rolling_3_Salary_Median', 'Player_Rolling_5_Salary_Mean', 'Player_Rolling_5_Salary_Std', 'Player_Rolling_5_Salary_Min', 'Player_Rolling_5_Salary_Max', 'Player_Rolling_5_Salary_Median', 'Player_Rolling_8_Salary_Mean', 'Player_Rolling_8_Salary_Std', 'Player_Rolling_8_Salary_Min', 'Player_Rolling_8_Salary_Max', 'Player_Rolling_8_Salary_Median', 'Player_Rolling_13_Salary_Mean', 'Player_Rolling_13_Salary_Std', 'Player_Rolling_13_Salary_Min', 'Player_Rolling_13_Salary_Max', 'Player_Rolling_13_Salary_Median', 'Player_Rolling_21_Salary_Mean', 'Player_Rolling_21_Salary_Std', 'Player_Rolling_21_Salary_Min', 'Player_Rolling_21_Salary_Max', 'Player_Rolling_21_Salary_Median', 'Player_Rolling_34_Salary_Mean', 'Player_Rolling_34_Salary_Std', 'Player_Rolling_34_Salary_Min', 'Player_Rolling_34_Salary_Max', 'Player_Rolling_34_Salary_Median', 'Player_Rolling_55_Salary_Mean', 'Player_Rolling_55_Salary_Std', 'Player_Rolling_55_Salary_Min', 'Player_Rolling_55_Salary_Max', 'Player_Rolling_55_Salary_Median', 'Salary_x_Player_Rolling_3_Salary_Mean', 'Salary_x_Player_Rolling_3_Salary_Std', 'Salary_x_Player_Rolling_3_Salary_Min', 'Salary_x_Player_Rolling_3_Salary_Max', 'Salary_x_Player_Rolling_3_Salary_Median', 'Salary_x_Player_Rolling_5_Salary_Mean', 'Salary_x_Player_Rolling_5_Salary_Std', 'Salary_x_Player_Rolling_5_Salary_Min', 'Salary_x_Player_Rolling_5_Salary_Max', 'Salary_x_Player_Rolling_5_Salary_Median', 'Salary_x_Player_Rolling_8_Salary_Mean', 'Salary_x_Player_Rolling_8_Salary_Std', 'Salary_x_Player_Rolling_8_Salary_Min', 'Salary_x_Player_Rolling_8_Salary_Max', 'Salary_x_Player_Rolling_8_Salary_Median', 'Salary_x_Player_Rolling_13_Salary_Mean', 'Salary_x_Player_Rolling_13_Salary_Std', 'Salary_x_Player_Rolling_13_Salary_Min', 'Salary_x_Player_Rolling_13_Salary_Max', 'Salary_x_Player_Rolling_13_Salary_Median', 'Salary_x_Player_Rolling_21_Salary_Mean', 'Salary_x_Player_Rolling_21_Salary_Std', 'Salary_x_Player_Rolling_21_Salary_Min', 'Salary_x_Player_Rolling_21_Salary_Max', 'Salary_x_Player_Rolling_21_Salary_Median', 'Salary_x_Player_Rolling_34_Salary_Mean', 'Salary_x_Player_Rolling_34_Salary_Std', 'Salary_x_Player_Rolling_34_Salary_Min', 'Salary_x_Player_Rolling_34_Salary_Max', 'Salary_x_Player_Rolling_34_Salary_Median', 'Salary_x_Player_Rolling_55_Salary_Mean', 'Salary_x_Player_Rolling_55_Salary_Std', 'Salary_x_Player_Rolling_55_Salary_Min', 'Salary_x_Player_Rolling_55_Salary_Max', 'Salary_x_Player_Rolling_55_Salary_Median', 'GamesSinceOutlier_ActScore', 'GamesSinceOutlier_ActValue', 'GamesSinceOutlier_Mins', 'GamesSinceOutlier_Optimal_Own', 'Is_Outlier_Profile', 'Boosted_Projected_Own_1', 'Boosted_Projected_Points_1', 'Boosted_Projected_Value_1', 'Boosted_Projected_Minutes_1', 'Boosted_Projected_Own_2', 'Boosted_Projected_Points_2', 'Boosted_Projected_Value_2', 'Boosted_Projected_Minutes_2', 'Boosted_Projected_Own_3', 'Boosted_Projected_Points_3', 'Boosted_Projected_Value_3', 'Boosted_Projected_Minutes_3', 'Boosted_Projected_Own_4', 'Boosted_Projected_Points_4', 'Boosted_Projected_Value_4', 'Boosted_Projected_Minutes_4', 'Boosted_Projected_Own_5', 'Boosted_Projected_Points_5', 'Boosted_Projected_Value_5', 'Boosted_Projected_Minutes_5', 'Boosted_Projected_Own_6', 'Boosted_Projected_Points_6', 'Boosted_Projected_Value_6', 'Boosted_Projected_Minutes_6', 'Boosted_Projected_Own_7', 'Boosted_Projected_Points_7', 'Boosted_Projected_Value_7', 'Boosted_Projected_Minutes_7', 'Boosted_Projected_Own_8', 'Boosted_Projected_Points_8', 'Boosted_Projected_Value_8', 'Boosted_Projected_Minutes_8', 'Boosted_Projected_Own_9', 'Boosted_Projected_Points_9', 'Boosted_Projected_Value_9', 'Boosted_Projected_Minutes_9', 'Boosted_Projected_Own_10', 'Boosted_Projected_Points_10', 'Boosted_Projected_Value_10', 'Boosted_Projected_Minutes_10', 'Boosted_Projected_Own_11', 'Boosted_Projected_Points_11', 'Boosted_Projected_Value_11', 'Boosted_Projected_Minutes_11', 'Boosted_Projected_Own_12', 'Boosted_Projected_Points_12', 'Boosted_Projected_Value_12', 'Boosted_Projected_Minutes_12', 'Boosted_Projected_Own_13', 'Boosted_Projected_Points_13', 'Boosted_Projected_Value_13', 'Boosted_Projected_Minutes_13', 'Boosted_Projected_Own_14', 'Boosted_Projected_Points_14', 'Boosted_Projected_Value_14', 'Boosted_Projected_Minutes_14', 'Boosted_Projected_Own_15', 'Boosted_Projected_Points_15', 'Boosted_Projected_Value_15', 'Boosted_Projected_Minutes_15', 'Boosted_Projected_Own_16', 'Boosted_Projected_Points_16', 'Boosted_Projected_Value_16', 'Boosted_Projected_Minutes_16', 'Boosted_Projected_Own_17', 'Boosted_Projected_Points_17', 'Boosted_Projected_Value_17', 'Boosted_Projected_Minutes_17', 'Boosted_Projected_Own_18', 'Boosted_Projected_Points_18', 'Boosted_Projected_Value_18', 'Boosted_Projected_Minutes_18', 'Boosted_Projected_Own_19', 'Boosted_Projected_Points_19', 'Boosted_Projected_Value_19', 'Boosted_Projected_Minutes_19', 'Boosted_Projected_Own_20', 'Boosted_Projected_Points_20', 'Boosted_Projected_Value_20', 'Boosted_Projected_Minutes_20', 'Boosted_Projected_Own_21', 'Boosted_Projected_Points_21', 'Boosted_Projected_Value_21', 'Boosted_Projected_Minutes_21', 'Boosted_Projected_Own_22', 'Boosted_Projected_Points_22', 'Boosted_Projected_Value_22', 'Boosted_Projected_Minutes_22', 'Boosted_Projected_Own_23', 'Boosted_Projected_Points_23', 'Boosted_Projected_Value_23', 'Boosted_Projected_Minutes_23', 'Boosted_Projected_Own_24', 'Boosted_Projected_Points_24', 'Boosted_Projected_Value_24', 'Boosted_Projected_Minutes_24', 'Boosted_Projected_Own_25', 'Boosted_Projected_Points_25', 'Boosted_Projected_Value_25', 'Boosted_Projected_Minutes_25', 'Boosted_Projected_Own_26', 'Boosted_Projected_Points_26', 'Boosted_Projected_Value_26', 'Boosted_Projected_Minutes_26', 'Boosted_Projected_Own_27', 'Boosted_Projected_Points_27', 'Boosted_Projected_Value_27', 'Boosted_Projected_Minutes_27', 'Boosted_Projected_Own_28', 'Boosted_Projected_Points_28', 'Boosted_Projected_Value_28', 'Boosted_Projected_Minutes_28', 'Boosted_Projected_Own_29', 'Boosted_Projected_Points_29', 'Boosted_Projected_Value_29', 'Boosted_Projected_Minutes_29', 'Boosted_Projected_Own_30', 'Boosted_Projected_Points_30', 'Boosted_Projected_Value_30', 'Boosted_Projected_Minutes_30', 'Boosted_Projected_Own_31', 'Boosted_Projected_Points_31', 'Boosted_Projected_Value_31', 'Boosted_Projected_Minutes_31', 'Boosted_Projected_Own_32', 'Boosted_Projected_Points_32', 'Boosted_Projected_Value_32', 'Boosted_Projected_Minutes_32', 'Boosted_Projected_Own_33', 'Boosted_Projected_Points_33', 'Boosted_Projected_Value_33', 'Boosted_Projected_Minutes_33', 'Boosted_Projected_Own_34', 'Boosted_Projected_Points_34', 'Boosted_Projected_Value_34', 'Boosted_Projected_Minutes_34', 'Boosted_Projected_Own_35', 'Boosted_Projected_Points_35', 'Boosted_Projected_Value_35', 'Boosted_Projected_Minutes_35', 'Boosted_Projected_Own_36', 'Boosted_Projected_Points_36', 'Boosted_Projected_Value_36', 'Boosted_Projected_Minutes_36', 'Boosted_Projected_Own_37', 'Boosted_Projected_Points_37', 'Boosted_Projected_Value_37', 'Boosted_Projected_Minutes_37', 'Boosted_Projected_Own_38', 'Boosted_Projected_Points_38', 'Boosted_Projected_Value_38', 'Boosted_Projected_Minutes_38', 'Boosted_Projected_Own_39', 'Boosted_Projected_Points_39', 'Boosted_Projected_Value_39', 'Boosted_Projected_Minutes_39', 'Boosted_Projected_Own_40', 'Boosted_Projected_Points_40', 'Boosted_Projected_Value_40', 'Boosted_Projected_Minutes_40', 'Last_Game_Proj_Error', 'Own_Trend', 'Salary_Value_Gap', 'Points_Value_Ratio', 'Slate_Own_Pressure', 'FPs_USG_Ratio', 'ActScore_Volatility', 'Own_Error', 'Player_Opp_ActScore', 'Fatigue_Factor', 'Opp_Strength', 'Def_v_Pos_FPs_Interaction', 'FGA_Mins_Interaction', 'Ast_Own_Interaction', 'Points_Own_Interaction', 'Slate_ActScore_Min', 'Slate_ActScore_Max', 'Slate_ActScore_Mean', 'Slate_ActScore_Median', 'Slate_ActScore_Std', 'Slate_ActScore_Sum', 'Slate_ActValue_Min', 'Slate_ActValue_Max', 'Slate_ActValue_Mean', 'Slate_ActValue_Median', 'Slate_ActValue_Std', 'Slate_ActValue_Sum', 'Slate_ActMinutes_Min', 'Slate_ActMinutes_Max', 'Slate_ActMinutes_Mean', 'Slate_ActMinutes_Median', 'Slate_ActMinutes_Std', 'Slate_ActMinutes_Sum', 'Slate_Optimal_Own_Min', 'Slate_Optimal_Own_Mean', 'Slate_Optimal_Own_Median', 'Slate_Optimal_Own_Std', 'Slate_Optimal_Own_Sum']

# selected_columns = ['Salary_x_Player_Rolling_3_Salary_Mean', 'Salary_x_Player_Rolling_3_Salary_Min', 'Salary_x_Player_Rolling_3_Salary_Max', 'Salary_x_Player_Rolling_3_Salary_Median', 'Salary_x_Player_Rolling_5_Salary_Mean', 'Salary_x_Player_Rolling_5_Salary_Min', 'Salary_x_Player_Rolling_5_Salary_Max', 'Salary_x_Player_Rolling_5_Salary_Median', 'Salary_x_Player_Rolling_8_Salary_Mean', 'Salary_x_Player_Rolling_8_Salary_Min', 'Salary_x_Player_Rolling_8_Salary_Max', 'Salary_x_Player_Rolling_8_Salary_Median', 'Salary_x_Player_Rolling_13_Salary_Mean', 'Salary_x_Player_Rolling_13_Salary_Min', 'Salary_x_Player_Rolling_13_Salary_Max', 'Salary_x_Player_Rolling_13_Salary_Median', 'Salary_x_Player_Rolling_21_Salary_Mean', 'Salary_x_Player_Rolling_21_Salary_Min', 'Salary_x_Player_Rolling_21_Salary_Max', 'Salary_x_Player_Rolling_21_Salary_Median', 'Salary_x_Player_Rolling_34_Salary_Mean', 'Salary_x_Player_Rolling_34_Salary_Min', 'Salary_x_Player_Rolling_34_Salary_Max', 'Salary_x_Player_Rolling_34_Salary_Median', 'Salary_x_Player_Rolling_55_Salary_Mean', 'Salary_x_Player_Rolling_55_Salary_Min', 'Salary_x_Player_Rolling_55_Salary_Max', 'Salary_x_Player_Rolling_55_Salary_Median','Salary', 'Inj', 'Home', 'Fav', 'Spread', 'Def_v_Pos', 'FPs', 'STDV', 'Min',
#                     'FGA', 'Pts', 'Reb', 'Ast', 'Stl', 'Blk', 'Tov', 'USG', 'FPPM', 'AVG_36', 'STDV_36', 'Floor',
#                     'Ceiling',
#                     'STDV1', 'FPPM1', 'Proj_Mins', 'FC_Proj', 'FPPM2', 'Mins', 'Value', 'Start', 'Projected_Own']



N_FEATURES = len(selected_columns)  # Define N_FEATURES after selected_columns

# Define fitness (maximize average lineup score)
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

def init_individual():
    feature_mask = [random.randint(0, 1) for _ in range(N_FEATURES)]
    weights = [random.random() for _ in range(N_FEATURES)]
    selected_sum = sum(w for f, w in zip(feature_mask, weights) if f == 1)
    if selected_sum > 0:
        weights = [w / selected_sum if f == 1 else 0 for f, w in zip(feature_mask, weights)]
    return creator.Individual(feature_mask + weights)

toolbox = base.Toolbox()
toolbox.register("individual", init_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=0.3)
toolbox.register("mutate_weights", tools.mutGaussian, mu=0, sigma=0.1, indpb=0.1)
toolbox.register("select", tools.selTournament, tournsize=3)

POSITION_ELIGIBILITY = {
    'PG': ['PG', 'G', 'UTIL'],
    'SG': ['SG', 'G', 'UTIL'],
    'SF': ['SF', 'F', 'UTIL'],
    'PF': ['PF', 'F', 'UTIL'],
    'C': ['C', 'UTIL'],
    'PG/SG': ['PG', 'SG', 'G', 'UTIL'],
    'SG/SF': ['SG', 'SF', 'G', 'F', 'UTIL'],
    'SF/PF': ['SF', 'PF', 'F', 'UTIL'],
    'PF/C': ['PF', 'C', 'F', 'UTIL'],
    'PG/SF': ['PG', 'SF', 'G', 'F', 'UTIL'],
}


# def evaluate_individual(individual, df, selected_columns, optimizer_params, use_sum_fitness=False):
#     feature_mask = individual[:N_FEATURES]
#     weights = individual[N_FEATURES:]
#
#     active_features = [col for col, mask in zip(selected_columns, feature_mask) if mask == 1]
#     active_weights = [w for w, mask in zip(weights, feature_mask) if mask == 1]
#
#     if not active_features:
#         return (0.0, 0.0, 0.0, 0.0), ([], [])
#
#     # Filter out zero weights
#     filtered_features = [f for f, w in zip(active_features, active_weights) if w != 0.0]
#     filtered_weights = [w for w in active_weights if w != 0.0]
#
#     if not filtered_features:
#         return (0.0, 0.0, 0.0, 0.0), ([], [])
#
#     X = df[filtered_features].fillna(0).values
#     proj = np.dot(X, filtered_weights)
#     df_copy = df.copy()
#     df_copy['Projected_Points'] = proj
#
#     unique_dates = sorted(df_copy['Date'].unique())[-32:]
#     df_subset = df_copy[df_copy['Date'].isin(unique_dates)]
#
#     date_args = [(date, group[['Player', 'Pos', 'Salary', 'Projected_Points', 'ActScore',
#                                'Team', 'Opp', 'Date', 'PlayerID', 'TeamID', 'OppID',
#                                'Win_Probability']], optimizer_params, 'pulp', i % 32)
#                  for i, (date, group) in enumerate(df_subset.groupby('Date')) if len(group) >= 8]
#
#     with Pool(32) as pool:
#         results = pool.map(process_single_date, date_args)
#
#     valid_results = [r for r in results if r is not None]
#     if not valid_results:
#         return (0.0, 0.0, 0.0, 0.0), (filtered_features, filtered_weights)
#
#     final_dfs = [r['df'] for r in valid_results]
#     final_df = pd.concat(final_dfs, ignore_index=True)
#
#     daily_stats = final_df.groupby('Date').agg({
#         'ActPts': ['max', 'mean', 'median','count'],
#         'PrePts': 'mean'
#     }).reset_index()
#     daily_stats.columns = ['Date', 'Max_Score', 'Avg_Score','Median_Score', 'Total_Lineups', 'Avg_Projected']
#
#     total_points = final_df['ActPts'].sum()
#     max_score = daily_stats['Max_Score'].max()
#     mean_max_scores = daily_stats['Median_Score'].median()
#
#     fitness = total_points if use_sum_fitness else mean_max_scores
#
#     # Return fitness as a scalar tuple, and additional info separately
#     return (fitness, total_points, max_score, mean_max_scores), (filtered_features, filtered_weights)

def evaluate_individual(individual, df, selected_columns, optimizer_params, use_sum_fitness=False):
    feature_mask = individual[:N_FEATURES]
    weights = individual[N_FEATURES:]

    active_features = [col for col, mask in zip(selected_columns, feature_mask) if mask == 1]
    active_weights = [w for w, mask in zip(weights, feature_mask) if mask == 1]

    if not active_features:
        return (0.0, 0.0, 0.0, 0.0), ([], [])

    # Filter out zero weights
    filtered_features = [f for f, w in zip(active_features, active_weights) if w != 0.0]
    filtered_weights = [w for w in active_weights if w != 0.0]

    if not filtered_features:
        return (0.0, 0.0, 0.0, 0.0), ([], [])

    X = df[filtered_features].fillna(0).values
    proj = np.dot(X, filtered_weights)
    df_copy = df.copy()
    df_copy['Projected_Points'] = proj

    unique_dates = sorted(df_copy['Date'].unique())[-32:]
    df_subset = df_copy[df_copy['Date'].isin(unique_dates)]

    date_args = [(date, group[['Player', 'Pos', 'Salary', 'Projected_Points', 'ActScore',
                               'Team', 'Opp', 'Date', 'PlayerID', 'TeamID', 'OppID',
                               'Win_Probability']], optimizer_params, 'pulp', i % 32)
                 for i, (date, group) in enumerate(df_subset.groupby('Date')) if len(group) >= 8]

    with Pool(32) as pool:
        results = pool.map(process_single_date, date_args)

    valid_results = [r for r in results if r is not None]
    if not valid_results:
        return (0.0, 0.0, 0.0, 0.0), (filtered_features, filtered_weights)

    final_dfs = [r['df'] for r in valid_results]
    final_df = pd.concat(final_dfs, ignore_index=True)

    daily_stats = final_df.groupby('Date').agg({
        'ActPts': ['max', 'mean', 'median', 'count'],
        'PrePts': 'mean'
    }).reset_index()
    daily_stats.columns = ['Date', 'Max_Score', 'Avg_Score', 'Median_Score', 'Total_Lineups', 'Avg_Projected']

    total_points = final_df['ActPts'].sum()
    max_score = daily_stats['Max_Score'].max()
    mean_max_scores = daily_stats['Median_Score'].median()

    # New fitness: sum of top 5 daily max scores
    top_n = 5
    top_max_scores = sorted(daily_stats['Max_Score'], reverse=True)[:top_n]
    fitness = sum(top_max_scores) if len(top_max_scores) == top_n else 0.0  # Ensure we have enough days

    # Return fitness as a scalar tuple, and additional info separately
    return (fitness, total_points, max_score, mean_max_scores), (filtered_features, filtered_weights)

def run_multi_date_analysis(days_back: int, method: str = 'pulp', load_solution: str = None, use_sum_fitness: bool = False,
                            max_features: int = 20):
    # [Existing data loading and preprocessing unchanged]
    df = pd.read_pickle(r'C:\Users\steve\PycharmProjects\NBA_OU\ranks.pkl')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    max_date = pd.to_datetime('2025-03-26')
    df = df[df['Date'] <= max_date]
    df = df.rename(columns={'Player': 'Name', 'Pos': 'Position'})
    df['Player'] = df.Name
    df['Pos'] = df.Position
    df.fillna(0, inplace=True)
    if 'Win_Probability' not in df.columns:
        df['Win_Probability'] = 0.5

    optimizer_params = {'num_lineups': 5}

    # Register the original evaluate_individual for the GA
    toolbox.register("evaluate", evaluate_individual, df=df, selected_columns=selected_columns,
                     optimizer_params=optimizer_params, use_sum_fitness=use_sum_fitness)

    # Wrapper for detailed stats (not registered in toolbox)
    def evaluate_with_stats(individual):
        # Call the original evaluate_individual directly
        (fit, total_pts, max_score, mean_max), (filtered_features, filtered_weights) = evaluate_individual(
            individual, df, selected_columns, optimizer_params, use_sum_fitness
        )
        # Compute daily_stats for reporting
        feature_mask = individual[:N_FEATURES]
        weights = individual[N_FEATURES:]
        active_features = [col for col, mask in zip(selected_columns, feature_mask) if mask == 1]
        active_weights = [w for w, mask in zip(weights, feature_mask) if mask == 1]
        filtered_features = [f for f, w in zip(active_features, active_weights) if w != 0.0]
        filtered_weights = [w for w in active_weights if w != 0.0]
        if not filtered_features:
            return (fit, total_pts, max_score, mean_max, None), (filtered_features, filtered_weights)
        X = df[filtered_features].fillna(0).values
        proj = np.dot(X, filtered_weights)
        df_copy = df.copy()
        df_copy['Projected_Points'] = proj
        unique_dates = sorted(df_copy['Date'].unique())[-32:]
        df_subset = df_copy[df_copy['Date'].isin(unique_dates)]
        date_args = [(date, group[['Player', 'Pos', 'Salary', 'Projected_Points', 'ActScore',
                                   'Team', 'Opp', 'Date', 'PlayerID', 'TeamID', 'OppID',
                                   'Win_Probability']], optimizer_params, 'pulp', i % 32)
                     for i, (date, group) in enumerate(df_subset.groupby('Date')) if len(group) >= 8]
        with Pool(32) as pool:
            results = pool.map(process_single_date, date_args)
        valid_results = [r for r in results if r is not None]
        if not valid_results:
            return (fit, total_pts, max_score, mean_max, None), (filtered_features, filtered_weights)
        final_dfs = [r['df'] for r in valid_results]
        final_df = pd.concat(final_dfs, ignore_index=True)
        daily_stats = final_df.groupby('Date').agg({
            'ActPts': ['max', 'mean', 'median', 'count'],
            'PrePts': 'mean'
        }).reset_index()
        daily_stats.columns = ['Date', 'Max_Score', 'Avg_Score', 'Median_Score', 'Total_Lineups', 'Avg_Projected']
        return (fit, total_pts, max_score, mean_max, daily_stats), (filtered_features, filtered_weights)

    # [Existing init_individual_limited, mate_limited, mutate_limited unchanged]
    def init_individual_limited():
        num_features = random.randint(2, max_features)
        feature_mask = [1 if i < num_features else 0 for i in range(N_FEATURES)]
        random.shuffle(feature_mask)
        weights = [random.random() if f == 1 else 0 for f in feature_mask]
        selected_sum = sum(weights)
        if selected_sum > 0:
            weights = [w / selected_sum for w in weights]
        return creator.Individual(feature_mask + weights)

    def mate_limited(ind1, ind2):
        child1, child2 = [toolbox.clone(ind) for ind in (ind1, ind2)]
        mask1, mask2 = child1[:N_FEATURES], child2[:N_FEATURES]
        for i in range(N_FEATURES):
            if random.random() < 0.5:
                mask1[i], mask2[i] = mask2[i], mask1[i]
        weights1, weights2 = child1[N_FEATURES:], child2[N_FEATURES:]
        alpha = 0.5
        for i in range(N_FEATURES):
            if mask1[i] == 1 and mask2[i] == 1:
                min_w = min(weights1[i], weights2[i])
                max_w = max(weights1[i], weights2[i])
                delta = max_w - min_w
                weights1[i] = random.uniform(min_w - alpha * delta, max_w + alpha * delta)
                weights2[i] = random.uniform(min_w - alpha * delta, max_w + alpha * delta)
        for child in (child1, child2):
            feature_mask = child[:N_FEATURES]
            weights = child[N_FEATURES:]
            num_active = sum(feature_mask)
            if num_active > max_features:
                ones = [i for i, x in enumerate(feature_mask) if x == 1]
                excess = num_active - max_features
                turn_off = random.sample(ones, excess)
                for idx in turn_off:
                    feature_mask[idx] = 0
                    weights[idx] = 0
            elif num_active < 2:
                zeros = [i for i, x in enumerate(feature_mask) if x == 0]
                needed = 2 - num_active
                turn_on = random.sample(zeros, min(needed, len(zeros)))
                for idx in turn_on:
                    feature_mask[idx] = 1
            selected_sum = sum(weights)
            if selected_sum > 0:
                weights = [w / selected_sum for w in weights]
            child[:] = feature_mask + weights
        return child1, child2

    def mutate_limited(individual, re_random_prob):
        if random.random() < re_random_prob:
            num_features = random.randint(2, max_features)
            feature_mask = [0] * N_FEATURES
            active_indices = random.sample(range(N_FEATURES), num_features)
            for idx in active_indices:
                feature_mask[idx] = 1
            weights = [random.random() if f == 1 else 0 for f in feature_mask]
        else:
            feature_mask = individual[:N_FEATURES]
            weights = individual[N_FEATURES:]
            mutated_mask, = tools.mutFlipBit(feature_mask, indpb=0.15)
            num_active = sum(mutated_mask)
            while num_active > max_features or num_active < 2:
                if num_active > max_features:
                    ones = [i for i, x in enumerate(mutated_mask) if x == 1]
                    if ones:
                        mutated_mask[random.choice(ones)] = 0
                elif num_active < 2:
                    zeros = [i for i, x in enumerate(mutated_mask) if x == 0]
                    if zeros:
                        mutated_mask[random.choice(zeros)] = 1
                num_active = sum(mutated_mask)
            weights = [w if f == 0 else max(0, w + random.gauss(0, 0.1)) for w, f in zip(weights, mutated_mask)]
        selected_sum = sum(weights)
        if selected_sum > 0:
            weights = [w / selected_sum for w in weights]
        return creator.Individual(feature_mask + weights),

    toolbox.register("individual", init_individual_limited)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("mate", mate_limited)
    toolbox.register("mutate", mutate_limited)
    toolbox.register("select", tools.selTournament, tournsize=2)

    def save_best_solution(hof, gen):
        best_ind = hof[0]
        feature_mask = best_ind[:N_FEATURES]
        weights = best_ind[N_FEATURES:]
        active_features = [col for col, mask in zip(selected_columns, feature_mask) if mask == 1]
        active_weights = [w for w, mask in zip(weights, feature_mask) if mask == 1]
        (_, _, _, _, daily_stats), _ = evaluate_with_stats(best_ind)  # Get detailed stats for saving
        top_5 = daily_stats.nlargest(5, 'Max_Score')[['Date', 'Max_Score']].to_dict('records') if daily_stats is not None else []
        solution_dict = {
            'features': active_features,
            'weights': active_weights,
            'fitness': best_ind.fitness.values[0],
            'total_points': best_ind.total_points,
            'max_score': best_ind.max_score,
            'mean_max_scores': best_ind.mean_max_scores,
            'top_5_days': [(str(row['Date']), row['Max_Score']) for row in top_5]
        }
        with open('best_solution.json', 'w') as f:
            json.dump(solution_dict, f, indent=4)
        print(f"\nSaved new best solution to 'best_solution.json' at generation {gen}")

    if load_solution and os.path.exists(load_solution):
        with open(load_solution, 'r') as f:
            solution_dict = json.load(f)
        active_features = solution_dict['features']
        active_weights = solution_dict['weights']
        print("\nLoaded Best Solution:")
        print("Features and Weights:")
        for feat, weight in zip(active_features, active_weights):
            print(f"{feat}: {weight:.4f}")
    else:
        if load_solution:
            print(f"\nWarning: '{load_solution}' not found. Running GA to generate a new solution.")
        pop_size = 50
        ngen = 100
        migration_interval = 2

        pop1 = toolbox.population(n=pop_size)
        pop2 = toolbox.population(n=pop_size)
        hof = tools.HallOfFame(5)
        best_fitness = float('-inf')

        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("max", np.max)

        print("\nEvaluating initial populations...")
        for pop in (pop1, pop2):
            for ind in pop:
                (fit, total_pts, max_score, mean_max), (filtered_features, filtered_weights) = toolbox.evaluate(ind)
                ind.fitness.values = (fit,)
                ind.total_points = total_pts
                ind.max_score = max_score
                ind.mean_max_scores = mean_max
                new_mask = [0] * N_FEATURES
                new_weights = [0.0] * N_FEATURES
                if len(filtered_features) > max_features:
                    filtered_pairs = sorted(zip(filtered_features, filtered_weights), key=lambda x: x[1], reverse=True)[:max_features]
                    filtered_features, filtered_weights = zip(*filtered_pairs)
                    filtered_features = list(filtered_features)
                    filtered_weights = list(filtered_weights)
                for feat, weight in zip(filtered_features, filtered_weights):
                    idx = selected_columns.index(feat)
                    new_mask[idx] = 1
                    new_weights[idx] = weight
                weight_sum = sum(new_weights)
                if weight_sum > 0:
                    new_weights = [w / weight_sum for w in new_weights]
                ind[:] = new_mask + new_weights
        hof.update(pop1 + pop2)
        if hof[0].fitness.values[0] > best_fitness:
            best_fitness = hof[0].fitness.values[0]
            save_best_solution(hof, -1)

        print("\nEvolution Progress (Reported at Each Generation):")
        print("Gen\tPop1 Avg\tPop1 Max\tPop2 Avg\tPop2 Max\tBest Fitness\tTop 5 Days (Date: Score)\tBig Days (>350)\tTop 3 Features")

        try:
            for gen in range(ngen):
                offspring1 = toolbox.select(pop1, len(pop1))
                offspring1 = list(map(toolbox.clone, offspring1))
                for child1, child2 in zip(offspring1[::2], offspring1[1::2]):
                    if random.random() < 0.7:
                        toolbox.mate(child1, child2)
                        del child1.fitness.values
                        del child2.fitness.values
                feature_counts1 = [sum(ind[:N_FEATURES]) for ind in pop1]
                std_dev1 = np.std(feature_counts1)
                re_random_prob1 = 0.3 if std_dev1 < 2.5 else 0.1
                for mutant in offspring1:
                    if random.random() < 0.5:
                        toolbox.mutate(mutant, re_random_prob=re_random_prob1)  # Fixed: Changed from toolbox.mate to toolbox.mutate
                        del mutant.fitness.values

                offspring2 = toolbox.select(pop2, len(pop2))
                offspring2 = list(map(toolbox.clone, offspring2))
                for child1, child2 in zip(offspring2[::2], offspring2[1::2]):
                    if random.random() < 0.7:
                        toolbox.mate(child1, child2)
                        del child1.fitness.values
                        del child2.fitness.values
                feature_counts2 = [sum(ind[:N_FEATURES]) for ind in pop2]
                std_dev2 = np.std(feature_counts2)
                re_random_prob2 = 0.8 if std_dev2 < 5 else 0.4
                for mutant in offspring2:
                    if random.random() < 0.8:
                        toolbox.mutate(mutant, re_random_prob=re_random_prob2)
                        del mutant.fitness.values

                for pop, offspring in [(pop1, offspring1), (pop2, offspring2)]:
                    for ind in offspring:
                        if not ind.fitness.valid:
                            (fit, total_pts, max_score, mean_max), (filtered_features, filtered_weights) = toolbox.evaluate(ind)
                            ind.fitness.values = (fit,)
                            ind.total_points = total_pts
                            ind.max_score = max_score
                            ind.mean_max_scores = mean_max
                            new_mask = [0] * N_FEATURES
                            new_weights = [0.0] * N_FEATURES
                            if len(filtered_features) > max_features:
                                filtered_pairs = sorted(zip(filtered_features, filtered_weights), key=lambda x: x[1], reverse=True)[:max_features]
                                filtered_features, filtered_weights = zip(*filtered_pairs)
                                filtered_features = list(filtered_features)
                                filtered_weights = list(filtered_weights)
                            for feat, weight in zip(filtered_features, filtered_weights):
                                idx = selected_columns.index(feat)
                                new_mask[idx] = 1
                                new_weights[idx] = weight
                            weight_sum = sum(new_weights)
                            if weight_sum > 0:
                                new_weights = [w / weight_sum for w in new_weights]
                            ind[:] = new_mask + new_weights

                elites1 = tools.selBest(pop1, k=1)
                elites2 = tools.selBest(pop2, k=1)
                pop1[:] = elites1 + toolbox.select(offspring1, pop_size - len(elites1))
                pop2[:] = elites2 + toolbox.select(offspring2, pop_size - len(elites2))

                for pop in (pop1, pop2):
                    feature_counts = [sum(ind[:N_FEATURES]) for ind in pop]
                    if max(feature_counts) - min(feature_counts) < 10:
                        num_to_replace = int(pop_size * 0.3)
                        random_individuals = toolbox.population(n=num_to_replace)
                        for ind in random_individuals:
                            (fit, total_pts, max_score, mean_max), (filtered_features, filtered_weights) = toolbox.evaluate(ind)
                            ind.fitness.values = (fit,)
                            ind.total_points = total_pts
                            ind.max_score = max_score
                            ind.mean_max_scores = mean_max
                            new_mask = [0] * N_FEATURES
                            new_weights = [0.0] * N_FEATURES
                            if len(filtered_features) > max_features:
                                filtered_pairs = sorted(zip(filtered_features, filtered_weights), key=lambda x: x[1], reverse=True)[:max_features]
                                filtered_features, filtered_weights = zip(*filtered_pairs)
                                filtered_features = list(filtered_features)
                                filtered_weights = list(filtered_weights)
                            for feat, weight in zip(filtered_features, filtered_weights):
                                idx = selected_columns.index(feat)
                                new_mask[idx] = 1
                                new_weights[idx] = weight
                            weight_sum = sum(new_weights)
                            if weight_sum > 0:
                                new_weights = [w / weight_sum for w in new_weights]
                            ind[:] = new_mask + new_weights
                        pop[-num_to_replace:] = random_individuals

                if gen % migration_interval == 0 and gen > 0:
                    migrants1 = tools.selBest(pop1, k=2)
                    migrants2 = tools.selBest(pop2, k=2)
                    pop1[-2:] = [toolbox.clone(ind) for ind in migrants2]
                    pop2[-2:] = [toolbox.clone(ind) for ind in migrants1]

                hof.update(pop1 + pop2)
                if hof[0].fitness.values[0] > best_fitness:
                    best_fitness = hof[0].fitness.values[0]
                    save_best_solution(hof, gen)

                # Enhanced reporting using evaluate_with_stats for the best individual
                record1 = stats.compile(pop1)
                record2 = stats.compile(pop2)
                best_ind = hof[0]
                (_, _, _, _, daily_stats), (active_features, active_weights) = evaluate_with_stats(best_ind)
                top_5 = daily_stats.nlargest(5, 'Max_Score')[['Date', 'Max_Score']].to_dict('records') if daily_stats is not None else []
                top_5_str = "; ".join([f"{str(row['Date'])}: {row['Max_Score']:.1f}" for row in top_5])
                big_days = len([row['Max_Score'] for row in top_5 if row['Max_Score'] > 350]) if top_5 else 0
                top_3_feats = sorted(zip(active_features, active_weights), key=lambda x: x[1], reverse=True)[:3]
                top_3_str = "; ".join([f"{feat}: {weight:.4f}" for feat, weight in top_3_feats])
                print(f"{gen}\t{record1['avg']:.2f}\t\t{record1['max']:.2f}\t\t{record2['avg']:.2f}\t\t{record2['max']:.2f}\t\t"
                      f"{best_ind.fitness.values[0]:.2f}\t\t{top_5_str}\t{big_days}\t\t{top_3_str}")

        except KeyboardInterrupt:
            print("\nInterrupted by user. Saving current best solution...")
            save_best_solution(hof, gen)
            print("\nFinal Best Solution Summary:")
            best_ind = hof[0]
            (_, _, _, _, daily_stats), (active_features, active_weights) = evaluate_with_stats(best_ind)
            top_5 = daily_stats.nlargest(5, 'Max_Score')[['Date', 'Max_Score']].to_dict('records') if daily_stats is not None else []
            print(f"Fitness (Sum of Top 5 Max Scores): {best_ind.fitness.values[0]:.2f}")
            print("Top 5 Days:")
            for row in top_5:
                print(f"  {str(row['Date'])}: {row['Max_Score']:.1f}")
            big_days = len([row['Max_Score'] for row in top_5 if row['Max_Score'] > 350]) if top_5 else 0
            print(f"Days > 350 Points: {big_days}")
            print("Top Features and Weights:")
            top_feats = sorted(zip(active_features, active_weights), key=lambda x: x[1], reverse=True)
            for feat, weight in top_feats:
                print(f"  {feat}: {weight:.4f}")
            print("Terminating gracefully.")
            return df

        if hof[0].fitness.values[0] > best_fitness:
            save_best_solution(hof, ngen - 1)

        # Final summary
        print("\nFinal Best Solution Summary:")
        best_ind = hof[0]
        (_, _, _, _, daily_stats), (active_features, active_weights) = evaluate_with_stats(best_ind)
        top_5 = daily_stats.nlargest(5, 'Max_Score')[['Date', 'Max_Score']].to_dict('records') if daily_stats is not None else []
        print(f"Fitness (Sum of Top 5 Max Scores): {best_ind.fitness.values[0]:.2f}")
        print("Top 5 Days:")
        for row in top_5:
            print(f"  {str(row['Date'])}: {row['Max_Score']:.1f}")
        big_days = len([row['Max_Score'] for row in top_5 if row['Max_Score'] > 350]) if top_5 else 0
        print(f"Days > 350 Points: {big_days}")
        print("Top Features and Weights:")
        top_feats = sorted(zip(active_features, active_weights), key=lambda x: x[1], reverse=True)
        for feat, weight in top_feats:
            print(f"  {feat}: {weight:.4f}")

    X = df[active_features].fillna(0).values
    df['Projected_Points'] = np.dot(X, active_weights)
    unique_dates = sorted(df['Date'].unique())[-days_back:]
    df = df[df['Date'].isin(unique_dates)]
    df.to_csv('GA_PULP_PROJECTIONS.csv',index=False)
    return df
def analyze_results(df):
    if df.empty:
        print("No data to analyze")
        return df

    try:
        total_dates = len(df)
        total_lineups = df['Total_Lineups'].sum()

        print("\nDetailed Results Analysis")
        print("=" * 80)
        print(f"\nOverall Statistics:")
        print(f"Total dates analyzed: {total_dates}")
        print(f"Total lineups generated: {total_lineups}")
        print(f"Average lineups per date: {total_lineups / total_dates:.1f}")

        print("\nPerformance Metrics:")
        print(f"Average lineup score: {df['Avg_Score'].mean():.1f}")
        print(f"Average projected score: {df['Avg_Projected'].mean():.1f}")
        print(f"Average maximum score: {df['Max_Score'].mean():.1f}")
        print(f"Average projection accuracy: {df['Projection_Accuracy'].mean():.1f}%")

        return df

    except Exception as e:
        print(f"Error in analyze_results: {str(e)}")
        return df

def analyze_gpp_performance(df):
    if df.empty:
        print("No data to analyze")
        return None  # Explicitly return None for clarity

    total_days = len(df)
    total_lineups = df['Total_Lineups'].sum()

    print("\nGPP Performance Analysis")
    print("=" * 50)
    print(f"Total days analyzed: {total_days}")
    print(f"Total lineups analyzed: {total_lineups}")

    thresholds = {
        325: "Min Cash (325+)",
        350: "Top 10% (350+)",
        375: "Top 1% (375+)",
        400: "Potential Win (400+)"
    }

    # Lineup-level analysis
    print("\nPerformance by Threshold (All Lineups):")
    lineup_threshold_results = {}
    if 'All_Lineup_Scores' in df.columns:
        for threshold, label in thresholds.items():
            total_exceeding = df['All_Lineup_Scores'].apply(
                lambda scores: sum(1 for s in scores if s >= threshold)
            ).sum()
            pct = (total_exceeding / total_lineups) * 100
            print(f"{label}: {total_exceeding} lineups ({pct:.1f}%)")
            lineup_threshold_results[label] = pct
    else:
        print("Individual lineup scores not available for analysis")

    # Date-level analysis
    print("\nPerformance by Threshold (Days with At Least One Lineup):")
    date_threshold_results = {}
    if 'All_Lineup_Scores' in df.columns:
        for threshold, label in thresholds.items():
            days_exceeding = df['All_Lineup_Scores'].apply(
                lambda scores: any(s >= threshold for s in scores)
            ).sum()
            pct = (days_exceeding / total_days) * 100
            print(f"{label}: {days_exceeding} days ({pct:.1f}%)")
            date_threshold_results[label] = pct
    else:
        print("Individual lineup scores not available for analysis")

    return {
        'total_days': total_days,
        'total_lineups': total_lineups,
        'lineup_thresholds': lineup_threshold_results,
        'date_thresholds': date_threshold_results
    }

@dataclass
class Player:
    name: str
    positions: List[str]
    base_positions: List[str]
    salary: int
    projected: float
    actual: float
    team: str
    opponent: str
    game_time: datetime
    player_id: int
    team_id: int
    opp_id: int
    win_probability: float

class FastDraftKingsNBAOptimizer:
    def __init__(self):
        self.SALARY_CAP = 50000
        self.MIN_SALARY = 49800
        self.ROSTER_SIZE = 8
        self.ROSTER_CONSTRUCTION = [
            {'pos': 'PG', 'eligible': ['PG']},
            {'pos': 'SG', 'eligible': ['SG']},
            {'pos': 'SF', 'eligible': ['SF']},
            {'pos': 'PF', 'eligible': ['PF']},
            {'pos': 'C', 'eligible': ['C']},
            {'pos': 'G', 'eligible': ['PG', 'SG']},
            {'pos': 'F', 'eligible': ['SF', 'PF']},
            {'pos': 'UTIL', 'eligible': ['PG', 'SG', 'SF', 'PF', 'C']}
        ]
        self.POSITIONS = [slot['pos'] for slot in self.ROSTER_CONSTRUCTION]

    def create_player_pool(self, df: pd.DataFrame) -> List[Player]:
        player_pool = []
        for _, row in df.iterrows():
            pos = row['Pos'].strip()
            eligible_positions = POSITION_ELIGIBILITY.get(pos, ['UTIL'])
            if pos not in POSITION_ELIGIBILITY:
                logging.warning(f"Unknown position {pos} for {row['Name']}")
            player = Player(
                name=row['Player'],
                positions=eligible_positions,
                base_positions=[pos],
                salary=int(row['Salary']),
                projected=float(row['Projected_Points']),
                actual=float(row.get('ActScore', 0)),
                team=row['Team'],
                opponent=row['Opp'],
                game_time=pd.to_datetime(row['Date']),
                player_id=int(row['PlayerID']),
                team_id=int(row['TeamID']),
                opp_id=int(row['OppID']),
                win_probability=float(row['Win_Probability'])
            )
            player_pool.append(player)
        return player_pool

    def optimize_lineups(self, player_pool: List[Player], num_lineups: int = 20) -> List[List[Tuple[Player, str]]]:
        if len(player_pool) < self.ROSTER_SIZE:  # ROSTER_SIZE = 8
            logging.warning(f"Pool too small: {len(player_pool)} players")
            return []

        all_lineups = []
        unique_player_sets = set()  # Track unique sets of 8 players

        logging.info(f"Starting optimization: Pool={len(player_pool)}, Target={num_lineups}")
        # Log position distribution
        pos_counts = defaultdict(int)
        for p in player_pool:
            for pos in p.positions:
                pos_counts[pos] += 1
        logging.info(f"Position counts: {dict(pos_counts)}")

        for iteration in range(num_lineups * 10):  # 200 attempts for 20 lineups
            if len(all_lineups) >= num_lineups:
                break

            prob = pulp.LpProblem(f"Lineup_{iteration}", pulp.LpMaximize)
            vars_dict = {}

            for player in player_pool:
                for slot in self.ROSTER_CONSTRUCTION:
                    pos = slot['pos']
                    if pos in player.positions and any(p in slot['eligible'] for p in player.base_positions):
                        var_key = f"{player.name}_{pos}"
                        vars_dict[var_key] = (pulp.LpVariable(var_key, cat='Binary'), player, pos)

            if not vars_dict:
                logging.warning(f"Iteration {iteration}: No variables available")
                break

            # Maximize projected points
            prob += pulp.lpSum(v[1].projected * v[0] for v in vars_dict.values())

            # Salary cap
            prob += pulp.lpSum(v[1].salary * v[0] for v in vars_dict.values()) <= self.SALARY_CAP

            # Position constraints
            for slot in self.ROSTER_CONSTRUCTION:
                slot_vars = [v[0] for v in vars_dict.values() if v[2] == slot['pos']]
                if not slot_vars:
                    logging.error(f"Iteration {iteration}: No players for {slot['pos']}")
                    break
                prob += pulp.lpSum(slot_vars) == 1

            # No duplicates within a lineup
            player_names = set(v[1].name for v in vars_dict.values())
            for name in player_names:
                player_vars = [v[0] for v in vars_dict.values() if v[1].name == name]
                prob += pulp.lpSum(player_vars) <= 1

            # Exclude previous sets of 8 players
            if all_lineups:
                for prev_player_set in unique_player_sets:
                    prev_vars = [v[0] for v in vars_dict.values() if v[1].name in prev_player_set]
                    prob += pulp.lpSum(prev_vars) <= self.ROSTER_SIZE - 1  # Can't reuse all 8

            status = prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=60))
            if status != pulp.LpStatusOptimal:
                logging.debug(f"Iteration {iteration}: Solver failed - {pulp.LpStatus[status]}")
                continue

            lineup = [(v[1], v[2]) for v in vars_dict.values() if v[0].value() > 0.985]
            if len(lineup) != self.ROSTER_SIZE:
                logging.warning(f"Iteration {iteration}: Incomplete lineup - {len(lineup)}")
                continue

            # Define uniqueness by the set of player names, not positions
            player_set = frozenset(p.name for p, _ in lineup)  # frozenset for hashability
            if player_set not in unique_player_sets:
                all_lineups.append(lineup)
                unique_player_sets.add(player_set)
                logging.debug(
                    f"Iteration {iteration}: Added lineup {len(all_lineups)}, Score: {sum(p.projected for p, _ in lineup):.2f}")

        logging.info(f"Generated {len(all_lineups)}/{num_lineups} lineups")
        return all_lineups

def process_single_date(args):
    date, group, optimizer_params, method, worker_id = args
    logging.debug(f"Worker {worker_id} processing date {date} with {len(group)} players")
    optimizer = FastDraftKingsNBAOptimizer()
    if len(group) < 8:
        logging.warning(f"Worker {worker_id}: Skipping date {date}: only {len(group)} players")
        return None  # Return None instead of empty DataFrame for clarity
    try:
        player_pool = optimizer.create_player_pool(group)
        logging.info(f"Worker {worker_id}: Player pool size for {date}: {len(player_pool)}")
        if len(player_pool) < 8:
            logging.warning(f"Worker {worker_id}: Skipping date {date}: player pool has only {len(player_pool)} players")
            return None
        if method == 'pulp':
            lineups = optimizer.optimize_lineups(
                player_pool=player_pool,
                num_lineups=optimizer_params['num_lineups']
            )
        else:
            lineups = generate_random_lineups(
                (player_pool, worker_id, str(date), optimizer_params)
            )
        logging.info(f"Worker {worker_id}: Generated {len(lineups)} lineups for {date}")
        dk_lineup_data = []
        all_scores = []  # Collect all actual scores
        positions = ['PG', 'SG', 'SF', 'PF', 'C', 'G', 'F', 'UTIL']

        for lineup in lineups:
            lineup_dict = {
                'Date': date,
                'PrePts': sum(p.projected for p, _ in lineup),
                'ActPts': sum(p.actual for p, _ in lineup),
            }
            pos_dict = {pos: player for player, pos in lineup}
            total_salary = 0

            for pos in positions:
                player = pos_dict.get(pos)
                if player:
                    lineup_dict[f'{pos}'] = player.player_id
                    lineup_dict[f'{pos}_Salary'] = player.salary
                    lineup_dict[f'{pos}_PrePts'] = player.projected
                    lineup_dict[f'{pos}_ActPts'] = player.actual
                    total_salary += player.salary
                else:
                    lineup_dict[f'{pos}'] = None
                    lineup_dict[f'{pos}_Salary'] = None
                    lineup_dict[f'{pos}_PrePts'] = None
                    lineup_dict[f'{pos}_ActPts'] = None
            lineup_dict['Total_Salary'] = total_salary
            dk_lineup_data.append(lineup_dict)
            all_scores.append(lineup_dict['ActPts'])  # Add actual score to list

        column_order = (
            ['Date', 'Total_Salary', 'PrePts', 'ActPts'] +
            ['PG', 'SG', 'SF', 'PF', 'C', 'G', 'F', 'UTIL'] +
            [f'{pos}_Salary' for pos in positions] +
            [f'{pos}_PrePts' for pos in positions] +
            [f'{pos}_ActPts' for pos in positions]
        )

        transformed_df = pd.DataFrame(dk_lineup_data)[column_order]
        return {'df': transformed_df, 'all_scores': all_scores}  # Return dict with DataFrame and scores
    except Exception as e:
        logging.error(f"Worker {worker_id}: Error processing date {date}: {str(e)}", exc_info=True)
        raise

def update_selected_rank_aggregates(df, selected_cols, mean_col_name='Rank_Mean', median_col_name='Rank_Median'):
    import pandas as pd
    import numpy as np

    # Ensure selected_cols exist in the DataFrame
    valid_cols = [col for col in selected_cols if col in df.columns]
    if not valid_cols:
        raise ValueError("None of the selected columns exist in the DataFrame")

    if len(valid_cols) < len(selected_cols):
        print(f"Warning: Only {len(valid_cols)} of {len(selected_cols)} selected columns found in DataFrame")
        print(f"Valid columns used: {valid_cols}")

    # Calculate mean and median for the selected columns
    df[mean_col_name] = df[valid_cols].mean(axis=1)
    df[median_col_name] = df[valid_cols].median(axis=1)

    print(f"Updated '{mean_col_name}' and '{median_col_name}' based on {len(valid_cols)} columns")
    print(f"Columns used: {valid_cols}")
    print(f"Sample of updated {mean_col_name}: {df[mean_col_name].head().to_list()}")
    print(f"Sample of updated {median_col_name}: {df[median_col_name].head().to_list()}")

    return df


if __name__ == "__main__":
    num_workers = 32

    try:
        days_back = int(input("How many days back? ").strip())
        if days_back <= 0:
            raise ValueError("Number of days must be positive")
    except ValueError as e:
        print(f"Invalid input: {str(e)}. Please enter a positive integer.")
        sys.exit(1)

    start = time.time()
    # Option 1: Run GA with mean of daily max scores (default)
    #df = run_multi_date_analysis(days_back, method='pulp', use_sum_fitness=False)
    # Option 2: Run GA with sum of points as fitness (uncomment to use)
    #df = run_multi_date_analysis(days_back, method='pulp', use_sum_fitness=True)
    # Option 3: Load previous solution (uncomment to use)
    df = run_multi_date_analysis(days_back, method='pulp', load_solution='best_solution.json', use_sum_fitness=False)

    if not df.empty:
        optimizer_params = {'num_lineups': 20}  # Set to 20 lineups per day for final output
        date_args = [(date, group[['Player', 'Pos', 'Salary', 'Projected_Points', 'ActScore',
                                   'Team', 'Opp', 'Date', 'PlayerID', 'TeamID', 'OppID',
                                   'Win_Probability']], optimizer_params, 'pulp', i % num_workers)
                     for i, (date, group) in enumerate(df.groupby('Date')) if len(group) >= 8]

        print(f"Processing {len(date_args)} dates with {num_workers} workers...")
        logging.info(f"Total dates to process: {len(date_args)}")

        with Pool(num_workers) as pool:
            results = pool.map(process_single_date, date_args)

        valid_results = [r for r in results if r is not None]
        if not valid_results:
            logging.error("No valid results generated")
            print("No valid lineups generated")
            sys.exit(1)

        final_dfs = [r['df'] for r in valid_results]
        all_scores_by_date = {r['df']['Date'].iloc[0]: r['all_scores'] for r in valid_results}

        final_df = pd.concat(final_dfs, ignore_index=True)

        daily_stats = final_df.groupby('Date').agg({
            'ActPts': ['max', 'mean', 'count'],
            'PrePts': 'mean'
        }).reset_index()
        daily_stats.columns = ['Date', 'Max_Score', 'Avg_Score', 'Total_Lineups', 'Avg_Projected']

        daily_stats['All_Lineup_Scores'] = daily_stats['Date'].map(all_scores_by_date)
        daily_stats['Projection_Accuracy'] = daily_stats.apply(
            lambda row: 100 * (1 - abs(row['Avg_Projected'] - row['Avg_Score']) / row['Avg_Projected'])
            if row['Avg_Projected'] > 0 else 0, axis=1
        )

        # Calculate and display total points for final lineups
        total_points_final = final_df['ActPts'].sum()
        print(f"\nTotal Points for All Final Lineups: {total_points_final:.0f}")

        output_file = f"NBA_DFS_lineups_{optimizer_params['num_lineups']}_per_day_with_stats_pulp.csv"
        final_df.to_csv(output_file, index=False)
        print(f"Saved {len(final_df)} lineups to: {output_file}")

        analyze_results(daily_stats)
        analyze_gpp_performance(daily_stats)

        print(f"Total runtime: {time.time() - start:.2f} seconds")
    else:
        print("Script completed with no results generated.")
        sys.exit(1)

# if __name__ == "__main__":
#     num_workers = 32
#
#     try:
#         days_back = int(input("How many days back? ").strip())
#         if days_back <= 0:
#             raise ValueError("Number of days must be positive")
#     except ValueError as e:
#         print(f"Invalid input: {str(e)}. Please enter a positive integer.")
#         sys.exit(1)
#
#     start = time.time()
#     df = run_multi_date_analysis(days_back, method='pulp')
#
#     if not df.empty:
#         optimizer_params = {'num_lineups': 1}  # Define for final lineup generation
#         date_args = [(date, group[['Player', 'Pos', 'Salary', 'Projected_Points', 'ActScore',
#                                    'Team', 'Opp', 'Date', 'PlayerID', 'TeamID', 'OppID',
#                                    'Win_Probability']], optimizer_params, 'pulp', i % num_workers)
#                      for i, (date, group) in enumerate(df.groupby('Date')) if len(group) >= 8]
#
#         print(f"Processing {len(date_args)} dates with {num_workers} workers...")
#         logging.info(f"Total dates to process: {len(date_args)}")
#
#         with Pool(num_workers) as pool:
#             results = pool.map(process_single_date, date_args)
#
#         valid_results = [r for r in results if r is not None]
#         if not valid_results:
#             logging.error("No valid results generated")
#             print("No valid lineups generated")
#             sys.exit(1)
#
#         final_dfs = [r['df'] for r in valid_results]
#         all_scores_by_date = {r['df']['Date'].iloc[0]: r['all_scores'] for r in valid_results}
#
#         final_df = pd.concat(final_dfs, ignore_index=True)
#
#         daily_stats = final_df.groupby('Date').agg({
#             'ActPts': ['max', 'mean', 'count'],
#             'PrePts': 'mean'
#         }).reset_index()
#         daily_stats.columns = ['Date', 'Max_Score', 'Avg_Score', 'Total_Lineups', 'Avg_Projected']
#
#         daily_stats['All_Lineup_Scores'] = daily_stats['Date'].map(all_scores_by_date)
#         daily_stats['Projection_Accuracy'] = daily_stats.apply(
#             lambda row: 100 * (1 - abs(row['Avg_Projected'] - row['Avg_Score']) / row['Avg_Projected'])
#             if row['Avg_Projected'] > 0 else 0, axis=1
#         )
#
#         output_file = f"NBA_DFS_lineups_{optimizer_params['num_lineups']}_per_day_with_stats_pulp.csv"
#         final_df.to_csv(output_file, index=False)
#         print(f"\nSaved {len(final_df)} lineups to: {output_file}")
#
#         analyze_results(daily_stats)
#         analyze_gpp_performance(daily_stats)
#
#         print(f"Total runtime: {time.time() - start:.2f} seconds")
#     else:
#         print("Script completed with no results generated.")
#         sys.exit(1)