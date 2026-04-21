from nba_api.stats.static import players
from nba_api.stats.endpoints import playergamelog, commonallplayers, leaguedashplayerstats
import pandas as pd
import sqlite3
import time
from requests.exceptions import Timeout, RequestException
from functools import wraps
import random
from datetime import datetime
import os


def init_database():
    """Initialize SQLite database with required tables"""
    conn = sqlite3.connect('nba_data.db')
    c = conn.cursor()

    # Create players table
    c.execute('''
        CREATE TABLE IF NOT EXISTS players (
            player_id TEXT PRIMARY KEY,
            player_name TEXT,
            last_updated TIMESTAMP
        )
    ''')

    # Create games table
    c.execute('''
        CREATE TABLE IF NOT EXISTS games (
            game_id TEXT,
            player_id TEXT,
            game_date DATE,
            season INTEGER,
            team_abbreviation TEXT,
            team_name TEXT,
            wl TEXT,
            min INTEGER,
            fgm INTEGER,
            fga INTEGER,
            fg_pct REAL,
            fg3m INTEGER,
            fg3a INTEGER,
            fg3_pct REAL,
            ftm INTEGER,
            fta INTEGER,
            ft_pct REAL,
            oreb INTEGER,
            dreb INTEGER,
            reb INTEGER,
            ast INTEGER,
            stl INTEGER,
            blk INTEGER,
            tov INTEGER,
            pf INTEGER,
            pts INTEGER,
            plus_minus INTEGER,
            PRIMARY KEY (game_id, player_id),
            FOREIGN KEY (player_id) REFERENCES players(player_id)
        )
    ''')

    conn.commit()
    return conn


def retry_with_backoff(retries=3, backoff_in_seconds=0.5):
    """Retry decorator with exponential backoff"""

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            x = 0
            while True:
                try:
                    return func(*args, **kwargs)
                except (Timeout, RequestException) as e:
                    if x == retries:
                        raise e
                    sleep = (backoff_in_seconds * 2 ** x + random.uniform(0, 0.5))
                    time.sleep(sleep)
                    x += 1
                    print(f"Retry {x}/{retries} after {sleep:.1f} seconds...")

        return wrapper

    return decorator


@retry_with_backoff(retries=3)
def get_relevant_players(season, min_games=20, min_minutes=10):
    """Get list of relevant players for a given season"""
    time.sleep(random.uniform(0.3, 0.7))

    stats = leaguedashplayerstats.LeagueDashPlayerStats(
        season=f'{season}-{str(season + 1)[-2:]}',
        per_mode_detailed='PerGame',
        timeout=30
    )

    df = stats.get_data_frames()[0]
    relevant_players = df[
        (df['GP'] >= min_games) &
        (df['MIN'] >= min_minutes)
        ]
    return relevant_players[['PLAYER_ID', 'PLAYER_NAME']].to_dict('records')


def normalize_column_names(df):
    """Normalize column names from NBA API response"""
    column_mapping = {
        'Team_Abbreviation': 'TEAM_ABBREVIATION',
        'Team_Name': 'TEAM_NAME',
        'MATCHUP': 'TEAM_NAME',  # Backup if Team_Name not present
        'Game_ID': 'GAME_ID',
        'WL': 'WL',
        'MIN': 'MIN',
        'FGM': 'FGM',
        'FGA': 'FGA',
        'FG_PCT': 'FG_PCT',
        'FG3M': 'FG3M',
        'FG3A': 'FG3A',
        'FG3_PCT': 'FG3_PCT',
        'FTM': 'FTM',
        'FTA': 'FTA',
        'FT_PCT': 'FT_PCT',
        'OREB': 'OREB',
        'DREB': 'DREB',
        'REB': 'REB',
        'AST': 'AST',
        'STL': 'STL',
        'BLK': 'BLK',
        'TOV': 'TOV',
        'PF': 'PF',
        'PTS': 'PTS',
        'PLUS_MINUS': 'PLUS_MINUS',
        'GAME_DATE': 'GAME_DATE'
    }

    # Create a mapping for both upper and lower case variations
    full_mapping = {}
    for key, value in column_mapping.items():
        full_mapping[key.upper()] = value
        full_mapping[key.lower()] = value

    # Rename columns if they exist
    df_columns = df.columns.str.upper()
    rename_dict = {col: full_mapping[col] for col in df_columns if col in full_mapping}
    df = df.rename(columns=rename_dict)

    return df


@retry_with_backoff(retries=3)
def get_player_games_for_season(player_id, season, last_game_date=None):
    """Get all games for a player in a specific season after last_game_date"""
    time.sleep(random.uniform(0.2, 0.5))

    try:
        game_log = playergamelog.PlayerGameLog(
            player_id=player_id,
            season=f'{season}-{str(season + 1)[-2:]}',
            timeout=30
        )
        df = game_log.get_data_frames()[0]

        if not df.empty:
            # Normalize column names
            df = normalize_column_names(df)

            # Parse dates with explicit format
            df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'], format='%Y-%m-%d', errors='coerce')
            df = df.dropna(subset=['GAME_DATE'])  # Remove rows with invalid dates

            if last_game_date:
                df = df[df['GAME_DATE'] > pd.to_datetime(last_game_date)]

            # Add season column
            df['SEASON'] = season

            # Extract team abbreviation from MATCHUP if TEAM_ABBREVIATION is missing
            if 'TEAM_ABBREVIATION' not in df.columns and 'MATCHUP' in df.columns:
                df['TEAM_ABBREVIATION'] = df['MATCHUP'].str.split().str[0]

            # Ensure required columns exist
            required_columns = ['GAME_ID', 'TEAM_ABBREVIATION', 'WL', 'MIN']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")

        return df
    except Exception as e:
        print(f"Error getting games for player {player_id} season {season}: {str(e)}")
        return pd.DataFrame()


def get_last_game_date(conn, player_id):
    """Get the most recent game date for a player from the database"""
    cursor = conn.cursor()
    cursor.execute('''
        SELECT MAX(game_date) 
        FROM games 
        WHERE player_id = ?
    ''', (player_id,))
    result = cursor.fetchone()[0]
    return result


def update_player_games(conn, player_id, player_name, games_df):
    """Update player games in the database"""
    if games_df.empty:
        return 0

    # Ensure all required columns exist with default values if necessary
    required_columns = {
        'GAME_ID': '',
        'TEAM_ABBREVIATION': '',
        'TEAM_NAME': '',
        'WL': '',
        'MIN': 0,
        'FGM': 0,
        'FGA': 0,
        'FG_PCT': 0.0,
        'FG3M': 0,
        'FG3A': 0,
        'FG3_PCT': 0.0,
        'FTM': 0,
        'FTA': 0,
        'FT_PCT': 0.0,
        'OREB': 0,
        'DREB': 0,
        'REB': 0,
        'AST': 0,
        'STL': 0,
        'BLK': 0,
        'TOV': 0,
        'PF': 0,
        'PTS': 0,
        'PLUS_MINUS': 0
    }

    for col, default_value in required_columns.items():
        if col not in games_df.columns:
            games_df[col] = default_value

    # Update players table
    cursor = conn.cursor()
    cursor.execute('''
        INSERT OR REPLACE INTO players (player_id, player_name, last_updated)
        VALUES (?, ?, ?)
    ''', (player_id, player_name, datetime.now()))

    # Prepare games data
    games_data = []
    for _, row in games_df.iterrows():
        game_data = (
            row['Game_ID'],
            player_id,
            row['GAME_DATE'].strftime('%Y-%m-%d'),
            row['SEASON'],
            row['TEAM_ABBREVIATION'],
            row.get('TEAM_NAME', ''),  # Some older data might not have team name
            row['WL'],
            row['MIN'],
            row['FGM'],
            row['FGA'],
            row['FG_PCT'],
            row['FG3M'],
            row['FG3A'],
            row['FG3_PCT'],
            row['FTM'],
            row['FTA'],
            row['FT_PCT'],
            row['OREB'],
            row['DREB'],
            row['REB'],
            row['AST'],
            row['STL'],
            row['BLK'],
            row['TOV'],
            row['PF'],
            row['PTS'],
            row['PLUS_MINUS']
        )
        games_data.append(game_data)

    # Insert games data
    cursor.executemany('''
        INSERT OR REPLACE INTO games (
            game_id, player_id, game_date, season,
            team_abbreviation, team_name, wl, min,
            fgm, fga, fg_pct, fg3m, fg3a, fg3_pct,
            ftm, fta, ft_pct, oreb, dreb, reb,
            ast, stl, blk, tov, pf, pts, plus_minus
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 
                 ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                 ?, ?, ?, ?, ?, ?, ?)
    ''', games_data)

    conn.commit()
    return len(games_data)


def collect_player_data(conn, player, start_season, end_season):
    """Collect all game data for a single player across seasons"""
    player_id = str(player['PLAYER_ID'])

    # Get the latest game date we have for this player
    last_game_date = get_last_game_date(conn, player_id)
    if last_game_date:
        print(f"Found existing data up to {last_game_date} for {player['PLAYER_NAME']}")

    total_new_games = 0
    for season in range(start_season, end_season + 1):
        print(f"Collecting {season}-{season + 1} season for {player['PLAYER_NAME']}...")

        games_df = get_player_games_for_season(player_id, season, last_game_date)
        if not games_df.empty:
            new_games = update_player_games(conn, player_id, player['PLAYER_NAME'], games_df)
            total_new_games += new_games
            print(f"Added {new_games} new games for season {season}")

        time.sleep(random.uniform(0.2, 0.4))

    return total_new_games > 0


def get_data_coverage_report(conn):
    """Generate a report of data coverage"""
    cursor = conn.cursor()

    # Get overall statistics
    cursor.execute('''
        SELECT 
            COUNT(DISTINCT player_id) as total_players,
            COUNT(DISTINCT game_id) as total_games,
            MIN(game_date) as earliest_game,
            MAX(game_date) as latest_game
        FROM games
    ''')
    overall_stats = cursor.fetchone()

    # Get per-season statistics
    cursor.execute('''
        SELECT 
            season,
            COUNT(DISTINCT player_id) as players,
            COUNT(DISTINCT game_id) as games
        FROM games
        GROUP BY season
        ORDER BY season DESC
    ''')
    season_stats = cursor.fetchall()

    return overall_stats, season_stats


def main():
    # Parameters
    current_year = datetime.now().year
    end_season = current_year - 0
    start_season = end_season - 10

    # Filtering parameters
    MIN_GAMES = 1
    MIN_MINUTES = 0

    # Initialize database
    conn = init_database()

    # Get relevant players for each season
    all_relevant_players = set()
    season_players = []

    for season in range(start_season, end_season + 1):
        print(f"\nGetting relevant players for season {season}-{season + 1}...")
        players_this_season = get_relevant_players(season, MIN_GAMES, MIN_MINUTES)
        season_players.extend(players_this_season)
        all_relevant_players.update([str(p['PLAYER_ID']) for p in players_this_season])
        time.sleep(random.uniform(0.2, 0.4))

    # Get unique players
    relevant_players = []
    seen_ids = set()
    for p in season_players:
        if str(p['PLAYER_ID']) not in seen_ids:
            relevant_players.append(p)
            seen_ids.add(str(p['PLAYER_ID']))

    print(f"\nFound {len(relevant_players)} relevant players across all seasons")

    # Process each player
    for i, player in enumerate(relevant_players, 1):
        print(f"\nProcessing player {i}/{len(relevant_players)}: {player['PLAYER_NAME']}")

        try:
            success = collect_player_data(conn, player, start_season, end_season)
            if success:
                print(f"Updated data for {player['PLAYER_NAME']}")
            else:
                print(f"No new data found for {player['PLAYER_NAME']}")

        except Exception as e:
            print(f"Error processing player {player['PLAYER_NAME']}: {str(e)}")
            continue

        time.sleep(random.uniform(0.5, 1.0))

    # Generate and print coverage report
    overall_stats, season_stats = get_data_coverage_report(conn)
    print("\nData Collection Summary:")
    print(f"Total Players: {overall_stats[0]}")
    print(f"Total Games: {overall_stats[1]}")
    print(f"Date Range: {overall_stats[2]} to {overall_stats[3]}")
    print("\nPer-Season Coverage:")
    for season_stat in season_stats:
        print(f"Season {season_stat[0]}: {season_stat[1]} players, {season_stat[2]} games")

    conn.close()
    print("\nData collection completed!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nScript interrupted by user. Progress has been saved in the database.")
        print("You can resume by running the script again - it will pick up where it left off.")
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        print("\nTips:")
        print("1. Check your internet connection")
        print("2. Try running the script again (the NBA API can be intermittent)")
        print("3. Consider using a VPN if you're getting blocked")