import csv
import os
import random
import sqlite3
from functools import wraps
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from train_model import train_model


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "model" / "rent_model.pkl"
HOUSES_PATH = DATASET_DIR / "houses_7500.csv"
RENT_DATA_PATH = DATASET_DIR / "rent_data_7500.csv"
DB_PATH = BASE_DIR / "rentify.db"

IMAGE_EXTENSIONS = {".jfif", ".jiff", ".jpg", ".jpeg", ".png", ".webp"}
PROP_FOLDER_CANDIDATES = {
    "apartment": ["apartment", "apartments"],
    "apartments": ["apartments", "apartment"],
    "duplex": ["duplex", "duplexes"],
    "independent house": ["independent", "independent house", "independent_house"],
    "independent": ["independent", "independent house", "independent_house"],
    "villa": ["villa", "villas"],
    "studio": ["studio", "studios"],
}

LAYOUT_FOLDER_MAP = {
    1: ("1BHK", "B"),
    2: ("2BHK", "C"),
    3: ("3BHK", "E"),
}

# Replace these 4 entries with your 4 admins' real names, emails, and passwords
DEFAULT_ADMINS = [
    ("Puneeth N P", "puneethnp30@gmail.com", "Ace@2122"),
    ("Shashank B", "shashank_b@gmail.com", "Shashank@1234"),
    ("Sujith S", "sujith_s_gowda@gmail.com", "Sujith@2006"),
    ("Sudharshan N R", "sudharshan_n_r@gmail.com", "Sudharshan@2209"),
]

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "rentify-secret-key-change-in-production")


# --------------------------------------------------
# 2. DATABASE HELPERS (USERS & ADMINS)
# --------------------------------------------------

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create users table and ensure all configured admins exist."""
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'admin')),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        for name, email, password in DEFAULT_ADMINS:
            normalized_email = email.strip().lower()
            existing = conn.execute(
                "SELECT id FROM users WHERE email = ?",
                (normalized_email,),
            ).fetchone()

            if not existing:
                conn.execute(
                    "INSERT INTO users (name, email, password_hash, role) VALUES (?, ?, ?, 'admin')",
                    (name, normalized_email, generate_password_hash(password)),
                )

        conn.commit()


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "error")
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper


def admin_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in as an Admin to access this page.", "error")
            return redirect(url_for("login", role="admin"))
        if session.get("user_role") != "admin":
            return "Access Denied: Admin privileges required.", 403
        return fn(*args, **kwargs)
    return wrapper


# --------------------------------------------------
# 3. CSV & IMAGE HELPERS
# --------------------------------------------------

def load_houses():
    """Load property dataset safely."""
    if not HOUSES_PATH.exists():
        print(f"House dataset not found: {HOUSES_PATH}")
        return pd.DataFrame()

    try:
        df = pd.read_csv(HOUSES_PATH)
        df.columns = df.columns.str.strip()

        for col in ["state", "district", "location", "property_type"]:
            if col in df.columns:
                df[col] = df[col].fillna("").astype(str).str.strip()

        for col in ["bhk", "rent", "bathrooms", "area"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    except Exception as exc:
        print(f"Error reading house dataset: {exc}")
        return pd.DataFrame()


def load_rent_data_for_area():
    """Load rent_data_7500.csv to look up house areas."""
    if not RENT_DATA_PATH.exists():
        return pd.DataFrame()

    try:
        df = pd.read_csv(RENT_DATA_PATH)
        df.columns = df.columns.str.strip()
        if "area" not in df.columns:
            return pd.DataFrame()

        for col in ["state", "district", "location"]:
            if col in df.columns:
                df[col + "_key"] = df[col].fillna("").astype(str).str.strip().str.casefold()

        df["bhk"] = pd.to_numeric(df["bhk"], errors="coerce")
        df["rent"] = pd.to_numeric(df["rent"], errors="coerce")
        df["area"] = pd.to_numeric(
            df["area"].astype(str).str.replace(",", "", regex=False).str.extract(r"(\d+(?:\.\d+)?)")[0],
            errors="coerce",
        )
        return df.dropna(subset=["area"])
    except Exception as exc:
        print(f"Error reading rent_data for area: {exc}")
        return pd.DataFrame()


def resolve_house_area(house: dict, rent_df: pd.DataFrame, fallback_bhk: int) -> int:
    """Get area from house record, or match from rent_data_7500.csv, or estimate from BHK."""
    raw_area = house.get("area")
    if raw_area is not None and pd.notna(raw_area):
        try:
            val = float(raw_area)
            if val > 0:
                return int(round(val))
        except (TypeError, ValueError):
            pass

    if not rent_df.empty and "area" in rent_df.columns:
        state_k = str(house.get("state", "")).strip().casefold()
        dist_k = str(house.get("district", "")).strip().casefold()
        loc_k = str(house.get("location", "")).strip().casefold()
        bhk_val = house.get("bhk", fallback_bhk)
        rent_val = house.get("rent")

        subset = rent_df[
            (rent_df["state_key"] == state_k)
            & (rent_df["district_key"] == dist_k)
            & (rent_df["location_key"] == loc_k)
            & (rent_df["bhk"] == bhk_val)
        ]
        if subset.empty:
            subset = rent_df[rent_df["bhk"] == bhk_val]

        if not subset.empty:
            if rent_val is not None and pd.notna(rent_val):
                idx = (subset["rent"] - float(rent_val)).abs().idxmin()
                matched_area = subset.loc[idx, "area"]
                if pd.notna(matched_area) and float(matched_area) > 0:
                    return int(round(float(matched_area)))
            median_area = subset["area"].median()
            if pd.notna(median_area) and float(median_area) > 0:
                return int(round(float(median_area)))

    return int(fallback_bhk or 2) * 550


def get_csv_info(csv_path: Path):
    """Return row count and headers for a CSV file."""
    if not csv_path.exists():
        return {"exists": False, "rows": 0, "columns": []}
    try:
        df = pd.read_csv(csv_path)
        return {
            "exists": True,
            "rows": len(df),
            "columns": [c.strip() for c in df.columns.tolist()],
        }
    except Exception:
        return {"exists": True, "rows": 0, "columns": []}


def append_record_to_csv(csv_path: Path, record: dict, default_columns: list):
    """Append a row to a CSV file while matching its existing column headers."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = {k.lower(): v for k, v in record.items()}

    if csv_path.exists() and csv_path.stat().st_size > 0:
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            headers = next(reader, None)

        if not headers:
            headers = default_columns

        with open(csv_path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) not in (b"\n", b"\r")

        row = {h: normalized.get(h.strip().lower(), "") for h in headers}
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            if needs_newline:
                f.write("\n")
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writerow(row)
    else:
        row = {h: normalized.get(h.strip().lower(), "") for h in default_columns}
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=default_columns)
            writer.writeheader()
            writer.writerow(row)


def get_property_images(prop_type: str, count: int) -> list:
    """Pick `count` real image files from the matching property-type folder."""
    images_root = BASE_DIR / "static" / "images"
    candidates = PROP_FOLDER_CANDIDATES.get(prop_type.strip().casefold(), ["recommend"])

    chosen_folder = None
    if images_root.exists():
        existing_dirs = {d.name.casefold(): d for d in images_root.iterdir() if d.is_dir()}
        for name in candidates:
            if name.casefold() in existing_dirs:
                chosen_folder = existing_dirs[name.casefold()]
                break

    if chosen_folder is not None:
        files = [
            f for f in chosen_folder.iterdir()
            if f.is_file() and f.suffix.casefold() in IMAGE_EXTENSIONS
        ]
        if files:
            picked = random.sample(files, count) if len(files) >= count else random.choices(files, k=count)
            return [f"{chosen_folder.name}/{f.name}" for f in picked]

    fallback_prefix = {
        "apartment": "A",
        "apartments": "A",
        "duplex": "D",
        "independent house": "I",
        "independent": "I",
        "villa": "V",
        "studio": "S",
    }
    key = prop_type.strip().casefold()
    prefix = fallback_prefix.get(key, "l")
    folder = candidates[0]
    ext = "jpg" if folder == "recommend" else "jfif"
    indices = random.sample(range(1, 11), count) if count <= 10 else random.choices(range(1, 11), k=count)
    return [f"{folder}/{prefix}{idx}.{ext}" for idx in indices]


def pick_folder_images(folder_name: str, prefix: str, count: int) -> list:
    """Pick `count` distinct layout sketch files from a BHK folder."""
    images_root = BASE_DIR / "static" / "images"
    if images_root.exists():
        existing_dirs = {d.name.casefold(): d for d in images_root.iterdir() if d.is_dir()}
        chosen = existing_dirs.get(folder_name.casefold())
        if chosen is not None:
            files = [
                f for f in chosen.iterdir()
                if f.is_file() and f.suffix.casefold() in IMAGE_EXTENSIONS
            ]
            if files:
                picked = random.sample(files, count) if len(files) >= count else random.choices(files, k=count)
                return [f"{chosen.name}/{f.name}" for f in picked]

    indices = random.sample(range(1, 9), count) if count <= 8 else random.choices(range(1, 9), k=count)
    return [f"{folder_name}/{prefix}{idx}.jfif" for idx in indices]


def get_layout_images(bhk: int) -> list:
    """1-3 BHK: 1 layout; 4 BHK: 2 from 2BHK; 5+ BHK: 1 from 2BHK + 1 from 3BHK."""
    if bhk in LAYOUT_FOLDER_MAP:
        folder_name, prefix = LAYOUT_FOLDER_MAP[bhk]
        return pick_folder_images(folder_name, prefix, 1)
    if bhk == 4:
        return pick_folder_images("2BHK", "C", 2)
    if bhk >= 5:
        floor1 = pick_folder_images("2BHK", "C", 1)[0]
        floor2 = pick_folder_images("3BHK", "E", 1)[0]
        return [floor1, floor2]
    return []


# --------------------------------------------------
# 4. RECOMMENDATION ENGINE (STRICT MATCHING ONLY)
# --------------------------------------------------

def recommend_houses(state, district, location, bhk, property_type, prediction, is_five_plus=False):
    df = load_houses()

    if df.empty:
        return []

    required = {"state", "district", "location", "bhk", "rent"}
    if not required.issubset(df.columns):
        print("Missing required columns in dataset")
        return []

    df = df.dropna(subset=["bhk", "rent"]).copy()
    if df.empty:
        return []

    has_prop_type = "property_type" in df.columns
    cols_to_key = ["state", "district", "location"] + (["property_type"] if has_prop_type else [])

    for col in cols_to_key:
        df[col + "_key"] = df[col].fillna("").astype(str).str.strip().str.casefold()

    state_key = state.strip().casefold()
    district_key = district.strip().casefold()
    location_key = location.strip().casefold()
    prop_type_key = property_type.strip().casefold()

    bhk_mask = (df["bhk"] >= 5) if is_five_plus else (df["bhk"] == bhk)
    mask = (
        (df["state_key"] == state_key)
        & (df["district_key"] == district_key)
        & (df["location_key"] == location_key)
        & bhk_mask
    )

    if has_prop_type and prop_type_key:
        mask = mask & (df["property_type_key"] == prop_type_key)

    candidates = df[mask].copy()
    if candidates.empty:
        return []

    candidates["rent_difference"] = (candidates["rent"] - prediction).abs()
    candidates = candidates.sort_values(by="rent_difference", ascending=True).head(6).copy()

    candidates.drop(
        columns=["state_key", "district_key", "location_key", "property_type_key", "rent_difference"],
        inplace=True,
        errors="ignore"
    )

    candidates = candidates.astype(object).where(pd.notna(candidates), None)
    records = candidates.to_dict(orient="records")

    if records:
        num_records = len(records)

        ba_indices = random.sample(range(1, 11), num_records)
        ha_indices = random.sample(range(1, 11), num_records)
        ki_indices = random.sample(range(1, 11), num_records)
        prop_images = get_property_images(property_type, num_records)
        rent_area_df = load_rent_data_for_area()

        owner_col = "contact_name" if "contact_name" in df.columns else None
        contact_col = "contact_phone" if "contact_phone" in df.columns else None

        for i, house in enumerate(records):
            raw_prop_type = house.get("property_type")
            clean_prop_type = (
                str(raw_prop_type).strip()
                if raw_prop_type and pd.notna(raw_prop_type) and str(raw_prop_type).strip() not in ["", "nan", "None"]
                else property_type
            )
            house["property_type"] = clean_prop_type
            house["house_image"] = prop_images[i]

            prop_bhk = int(house.get("bhk", bhk) or bhk)
            prop_bhk = max(1, min(5, prop_bhk))
            house["area"] = resolve_house_area(house, rent_area_df, prop_bhk)

            layout_imgs = get_layout_images(prop_bhk)
            house["image_layout_1"] = layout_imgs[0] if len(layout_imgs) >= 1 else None
            house["image_layout_2"] = layout_imgs[1] if len(layout_imgs) >= 2 else None

            house["image_bathroom"] = f"bathrooms/ba{ba_indices[i]}.jpg"
            house["image_hall"] = f"living/ha{ha_indices[i]}.jpg"
            house["image_kitchen"] = f"kitchen/ki{ki_indices[i]}.jpg"

            bed_indices = random.sample(range(1, 26), prop_bhk)
            for b_idx in range(1, 6):
                if b_idx <= prop_bhk:
                    house[f"image_bedroom_{b_idx}"] = f"bedrooms/be{bed_indices[b_idx - 1]}.jpg"
                else:
                    house[f"image_bedroom_{b_idx}"] = f"bedrooms/be{bed_indices[0]}.jpg"

            raw_owner = house.get(owner_col) if owner_col else None
            raw_contact = house.get(contact_col) if contact_col else None

            house["owner_name"] = (
                str(raw_owner).strip()
                if raw_owner and pd.notna(raw_owner) and str(raw_owner).strip() not in ["", "nan", "None"]
                else "Verified Owner"
            )
            house["contact_info"] = (
                str(raw_contact).strip()
                if raw_contact and pd.notna(raw_contact) and str(raw_contact).strip() not in ["", "nan", "None"]
                else "Available on Request"
            )

    return records


# --------------------------------------------------
# 5. AUTHENTICATION ROUTES (USER & ADMIN)
# --------------------------------------------------

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET" and "user_id" in session:
        if session.get("user_role") == "admin":
            return redirect(url_for("admin_dashboard"))
        return redirect(url_for("home"))

    default_role = request.args.get("role", "user")
    if default_role not in ("user", "admin"):
        default_role = "user"

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        selected_role = request.form.get("role", "user").strip().lower()

        if selected_role not in ("user", "admin"):
            selected_role = "user"

        with get_db() as conn:
            account = conn.execute(
                "SELECT id, name, email, password_hash, role FROM users WHERE email = ?",
                (email,),
            ).fetchone()

        if (
            account
            and check_password_hash(account["password_hash"], password)
            and account["role"] == selected_role
        ):
            session["user_id"] = account["id"]
            session["user_name"] = account["name"]
            session["user_email"] = account["email"]
            session["user_role"] = account["role"]

            if account["role"] == "admin":
                return redirect(url_for("admin_dashboard"))
            return redirect(url_for("home"))

        return render_template(
            "login.html",
            error="Invalid email, password, or selected section.",
            selected_role=selected_role,
        )

    return render_template("login.html", selected_role=default_role)


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET" and "user_id" in session:
        if session.get("user_role") == "admin":
            return redirect(url_for("admin_dashboard"))
        return redirect(url_for("home"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not all([name, email, password, confirm_password]):
            return render_template("register.html", error="All fields are required.")

        if password != confirm_password:
            return render_template("register.html", error="Passwords do not match.")

        if len(password) < 6:
            return render_template("register.html", error="Password must be at least 6 characters.")

        try:
            with get_db() as conn:
                conn.execute(
                    "INSERT INTO users (name, email, password_hash, role) VALUES (?, ?, ?, 'user')",
                    (name, email, generate_password_hash(password)),
                )
                conn.commit()
            flash("Account created successfully! Please log in.", "success")
            return redirect(url_for("login", role="user"))
        except sqlite3.IntegrityError:
            return render_template("register.html", error="An account with this email already exists.")

    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# --------------------------------------------------
# 6. ADMIN ROUTES (CHECK USERS & INSERT INTO BOTH CSVs)
# --------------------------------------------------

@app.route("/admin")
@admin_required
def admin_dashboard():
    with get_db() as conn:
        all_users = conn.execute(
            "SELECT id, name, email, role, created_at FROM users ORDER BY created_at DESC"
        ).fetchall()

    total_users = sum(1 for u in all_users if u["role"] == "user")
    total_admins = sum(1 for u in all_users if u["role"] == "admin")

    houses_info = get_csv_info(HOUSES_PATH)
    rent_data_info = get_csv_info(RENT_DATA_PATH)

    df = load_houses()
    property_types = (
        sorted([pt for pt in df["property_type"].dropna().unique().tolist() if pt])
        if not df.empty and "property_type" in df.columns
        else ["Apartment", "Villa", "Independent House", "Studio"]
    )

    return render_template(
        "admin.html",
        users=all_users,
        total_users=total_users,
        total_admins=total_admins,
        houses_info=houses_info,
        rent_data_info=rent_data_info,
        property_types=property_types,
    )


@app.route("/admin/insert", methods=["POST"])
@admin_required
def admin_insert_csv():
    state = request.form.get("state", "").strip()
    district = request.form.get("district", "").strip()
    location = request.form.get("location", "").strip()
    property_type = request.form.get("property_type", "").strip()
    bhk_raw = request.form.get("bhk", "").strip()
    rent_raw = request.form.get("rent", "").strip()
    area_raw = request.form.get("area", "").strip()
    bathrooms_raw = request.form.get("bathrooms", "2").strip()
    contact_name = request.form.get("contact_name", "").strip() or "Verified Owner"
    contact_phone = request.form.get("contact_phone", "").strip() or "Available on Request"
    retrain = request.form.get("retrain") == "1"

    if not all([state, district, location, property_type, bhk_raw, rent_raw, area_raw]):
        flash("State, District, Location, Property Type, BHK, Rent, and Area are required.", "error")
        return redirect(url_for("admin_dashboard"))

    try:
        bhk = int(bhk_raw)
        rent = int(float(rent_raw))
        area = int(float(area_raw))
        bathrooms = int(bathrooms_raw) if bathrooms_raw else 2
        if bhk < 1 or rent <= 0 or area <= 0 or bathrooms < 1:
            raise ValueError
    except ValueError:
        flash("BHK, Bathrooms, Area, and Rent must be valid positive numbers.", "error")
        return redirect(url_for("admin_dashboard"))

    record = {
        "state": state,
        "district": district,
        "location": location,
        "property_type": property_type,
        "bhk": bhk,
        "area": area,
        "rent": rent,
        "bathrooms": bathrooms,
        "contact_name": contact_name,
        "contact_phone": contact_phone,
    }

    try:
        append_record_to_csv(
            HOUSES_PATH,
            record,
            ["state", "district", "location", "property_type", "bhk", "area", "rent", "bathrooms", "contact_name", "contact_phone"],
        )
        append_record_to_csv(
            RENT_DATA_PATH,
            record,
            ["state", "district", "location", "property_type", "bhk", "area", "rent"],
        )

        msg = "Record inserted into both houses_7500.csv and rent_data_7500.csv!"
        if retrain:
            train_model()
            msg += " AI model retrained successfully."

        flash(msg, "success")
    except Exception as exc:
        app.logger.exception("CSV insert error")
        flash(f"Failed to insert record: {exc}", "error")

    return redirect(url_for("admin_dashboard"))


@app.route("/admin/retrain", methods=["POST"])
@admin_required
def admin_retrain_model():
    try:
        train_model()
        flash("Model retrained and saved to model/rent_model.pkl!", "success")
    except Exception as exc:
        app.logger.exception("Model retrain error")
        flash(f"Failed to retrain model: {exc}", "error")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/add_admin", methods=["POST"])
@admin_required
def admin_add_admin():
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")

    if not all([name, email, password]):
        flash("Name, email, and password are required to create an admin.", "error")
        return redirect(url_for("admin_dashboard"))

    if len(password) < 6:
        flash("Password must be at least 6 characters.", "error")
        return redirect(url_for("admin_dashboard"))

    try:
        with get_db() as conn:
            conn.execute(
                "INSERT INTO users (name, email, password_hash, role) VALUES (?, ?, ?, 'admin')",
                (name, email, generate_password_hash(password)),
            )
            conn.commit()
        flash(f"New admin '{email}' created successfully!", "success")
    except sqlite3.IntegrityError:
        flash("An account with this email already exists.", "error")

    return redirect(url_for("admin_dashboard"))


@app.route("/admin/make_admin/<int:user_id>", methods=["POST"])
@admin_required
def admin_make_admin(user_id):
    with get_db() as conn:
        conn.execute("UPDATE users SET role = 'admin' WHERE id = ?", (user_id,))
        conn.commit()
    flash("User promoted to Admin!", "success")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/delete_user/<int:user_id>", methods=["POST"])
@admin_required
def admin_delete_user(user_id):
    if user_id == session.get("user_id"):
        flash("You cannot delete your own active admin account.", "error")
        return redirect(url_for("admin_dashboard"))

    with get_db() as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()

    flash("User removed from database.", "success")
    return redirect(url_for("admin_dashboard"))


# --------------------------------------------------
# 7. API ROUTES FOR DYNAMIC DROPDOWNS
# --------------------------------------------------

@app.route("/get_districts/<path:state>")
@login_required
def get_districts(state):
    df = load_houses()
    if df.empty or "state" not in df.columns or "district" not in df.columns:
        return jsonify([])

    filtered = df[df["state"].str.strip().str.casefold() == state.strip().casefold()]
    districts = sorted(filtered["district"].dropna().unique().tolist())
    return jsonify(districts)


@app.route("/get_locations/<path:district>")
@login_required
def get_locations(district):
    df = load_houses()
    if df.empty or "district" not in df.columns or "location" not in df.columns:
        return jsonify([])

    filtered = df[df["district"].str.strip().str.casefold() == district.strip().casefold()]
    locations = sorted(filtered["location"].dropna().unique().tolist())
    return jsonify(locations)


# --------------------------------------------------
# 8. PAGE ROUTES (LOGIN REQUIRED FIRST)
# --------------------------------------------------

@app.route("/")
def home():
    if "user_id" not in session:
        return redirect(url_for("login"))

    df = load_houses()
    states = sorted(df["state"].dropna().unique().tolist()) if not df.empty and "state" in df.columns else []
    property_types = (
        sorted([pt for pt in df["property_type"].dropna().unique().tolist() if pt])
        if not df.empty and "property_type" in df.columns
        else ["Apartment", "Villa", "Independent House", "Studio"]
    )
    return render_template("index.html", states=states, property_types=property_types)


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    if not MODEL_PATH.exists():
        return "Model file not found. Please run train_model.py first.", 500

    state = request.form.get("state", "").strip()
    district = request.form.get("district", "").strip()
    location = request.form.get("location", "").strip()
    property_type = request.form.get("property_type", "").strip()
    bhk_input = request.form.get("bhk", "").strip()

    if not all([state, district, location, property_type, bhk_input]):
        return "Please fill in all search fields.", 400

    try:
        bhk = 5 if bhk_input == "5+" else int(bhk_input)
        if bhk < 1:
            raise ValueError
    except ValueError:
        return "Please select a valid BHK value.", 400

    try:
        model = joblib.load(MODEL_PATH)

        user_input = pd.DataFrame([{
            "state": state,
            "district": district,
            "location": location,
            "property_type": property_type,
            "bhk": bhk
        }])

        prediction = float(model.predict(user_input)[0])

        houses = recommend_houses(
            state=state,
            district=district,
            location=location,
            bhk=bhk,
            property_type=property_type,
            prediction=prediction,
            is_five_plus=(bhk_input == "5+")
        )

        return render_template(
            "result.html",
            prediction=round(prediction),
            state=state,
            district=district,
            location=location,
            property_type=property_type,
            bhk=bhk,
            houses=houses
        )

    except Exception as exc:
        app.logger.exception("Prediction error")
        return f"An error occurred while predicting rent: {exc}", 500


# --------------------------------------------------
# 9. INITIALIZE DB & RUN FLASK APPLICATION
# --------------------------------------------------

init_db()

if __name__ == "__main__":
    app.run(debug=True)