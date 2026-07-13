import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

SMOKING_ORDINAL = {'Non-smoker': 0, 'Former': 1, 'Light': 2, 'Heavy': 3}
ORAL_HYGIENE_ORDINAL = {'Good': 0, 'Fair': 1, 'Poor': 2}
BONE_QUALITY_ORDINAL = {'Type_1': 1, 'Type_2': 2, 'Type_3': 3, 'Type_4': 4}
TIMING_ORDINAL = {'Immediate': 0, 'Early': 1, 'Delayed': 2}
LOADING_ORDINAL = {'Immediate': 0, 'Early': 1, 'Delayed': 2}

def _safe_divide(numerator, denominator):
    return numerator / denominator.replace(0, np.nan)

def convertir_categoricas(df: pd.DataFrame) -> pd.DataFrame:
    df_func = df.copy()

    # ── Ordinales: reemplazás la original con numérica ──
    # (la necesitás para interactions y LGBM las maneja bien como numeric)
    ORDINALES = {
        'smoking_status':   SMOKING_ORDINAL,
        'oral_hygiene':     ORAL_HYGIENE_ORDINAL,
        'bone_quality':     BONE_QUALITY_ORDINAL,
        'placement_timing': TIMING_ORDINAL,
        'loading_protocol': LOADING_ORDINAL,
    }
    for col, mapping in ORDINALES.items():
        df_func[col] = df_func[col].map(mapping)  # sobreescribís, no duplicás

    # ── Nominales: dejás como category (LGBM hace su optimal split) ──
    NOMINALES = ['gender', 'jaw_location', 'implant_surface', 'restoration_type']
    for col in NOMINALES:
        df_func[col] = df_func[col].astype('category')

    return df_func

def agregar_helpers_riesgo(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Ordinales ya convertidas a numericas por convertir_categoricas.
    df["smoker_int"] = (df["smoking_status"] >= 2).astype(int)
    df["former_or_current_smoker"] = (df["smoking_status"] >= 1).astype(int)
    df["heavy_smoker"] = (df["smoking_status"] == 3).astype(int)

    df["poor_hygiene_flag"] = (df["oral_hygiene"] == 2).astype(int)
    df["fair_or_poor_hygiene"] = (df["oral_hygiene"] >= 1).astype(int)

    df["poor_bone_flag"] = (df["bone_quality"] >= 3).astype(int)
    df["type4_bone_flag"] = (df["bone_quality"] == 4).astype(int)

    # Nominales siguen como category, por eso se comparan contra strings.
    df["is_maxilla"] = (df["jaw_location"] == "Maxilla").astype(int)

    df["is_immediate_placement"] = (df["placement_timing"] == 0).astype(int)
    df["is_early_placement"] = (df["placement_timing"] == 1).astype(int)
    df["is_delayed_placement"] = (df["placement_timing"] == 2).astype(int)

    df["is_immediate_loading"] = (df["loading_protocol"] == 0).astype(int)
    df["is_early_loading"] = (df["loading_protocol"] == 1).astype(int)
    df["is_delayed_loading"] = (df["loading_protocol"] == 2).astype(int)

    df["is_single_crown"] = (df["restoration_type"] == "Single_Crown").astype(int)
    df["is_bridge"] = (df["restoration_type"] == "Bridge").astype(int)
    df["is_overdenture"] = (df["restoration_type"] == "Overdenture").astype(int)

    return df

def agregar_features_geometricas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    length = df["implant_length_mm"]
    diameter = df["implant_diameter_mm"]

    df["implant_surface_area_proxy"] = np.pi * diameter * length
    df["implant_cross_section_proxy"] = np.pi * (diameter / 2.0) ** 2
    df["implant_volume_proxy"] = df["implant_cross_section_proxy"] * length
    df["implant_aspect_ratio"] = _safe_divide(length, diameter)
    df["implant_inverse_diameter"] = _safe_divide(pd.Series(1.0, index=df.index), diameter)

    df["short_implant_flag"] = (length < 10).astype(int)
    df["very_short_implant_flag"] = (length < 8).astype(int)
    df["narrow_implant_flag"] = (diameter < 3.75).astype(int)
    df["wide_implant_flag"] = (diameter >= 5.0).astype(int)

    df["short_and_narrow_implant"] = (
        (df["short_implant_flag"] == 1) & (df["narrow_implant_flag"] == 1)
    ).astype(int)

    return df

def agregar_features_torque(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    torque = df["insertion_torque_ncm"]

    df["low_torque_flag"] = (torque < 15).astype(int)
    df["optimal_torque_flag"] = ((torque >= 15) & (torque <= 45)).astype(int)
    df["high_torque_flag"] = (torque > 45).astype(int)

    df["torque_risk_category"] = pd.cut(
        torque,
        bins=[-np.inf, 14.9, 45, np.inf],
        labels=["Low_Stability", "Optimal", "High_Compression"],
    ).astype("category")

    df["torque_per_diameter"] = _safe_divide(torque, df["implant_diameter_mm"])
    df["torque_per_length"] = _safe_divide(torque, df["implant_length_mm"])
    df["torque_per_surface_area"] = _safe_divide(torque, df["implant_surface_area_proxy"])
    df["torque_per_volume"] = _safe_divide(torque, df["implant_volume_proxy"])

    df["low_torque_poor_bone"] = df["low_torque_flag"] * df["poor_bone_flag"]
    df["high_torque_poor_bone"] = df["high_torque_flag"] * df["poor_bone_flag"]
    df["low_torque_immediate_loading"] = df["low_torque_flag"] * df["is_immediate_loading"]

    return df

def agregar_features_biologicas_periodontales(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["systemic_risk_score"] = (
        df["diabetes"]
        + df["vitamin_d_deficiency"]
        + df["smoker_int"]
    )

    df["inflammatory_risk_score"] = (
        df["history_periodontitis"]
        + df["fair_or_poor_hygiene"]
        + df["smoker_int"]
        + df["diabetes"]
    )

    df["periodontal_smoking_risk"] = df["history_periodontitis"] * df["smoker_int"]
    df["periodontal_heavy_smoking_risk"] = df["history_periodontitis"] * df["heavy_smoker"]
    df["periodontal_diabetes_risk"] = df["history_periodontitis"] * df["diabetes"]
    df["periodontal_poor_hygiene_risk"] = df["history_periodontitis"] * df["poor_hygiene_flag"]

    df["diabetes_smoking_risk"] = df["diabetes"] * df["smoker_int"]
    df["diabetes_poor_hygiene_risk"] = df["diabetes"] * df["poor_hygiene_flag"]
    df["vitamin_d_poor_bone_risk"] = df["vitamin_d_deficiency"] * df["poor_bone_flag"]

    return df

def agregar_features_oseas_quirurgicas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["poor_bone_maxilla"] = df["poor_bone_flag"] * df["is_maxilla"]
    df["type4_bone_maxilla"] = df["type4_bone_flag"] * df["is_maxilla"]

    df["poor_bone_immediate_placement"] = df["poor_bone_flag"] * df["is_immediate_placement"]
    df["poor_bone_immediate_loading"] = df["poor_bone_flag"] * df["is_immediate_loading"]
    df["poor_bone_augmentation"] = df["poor_bone_flag"] * df["bone_augmentation"]

    df["augmentation_immediate_placement"] = df["bone_augmentation"] * df["is_immediate_placement"]
    df["augmentation_immediate_loading"] = df["bone_augmentation"] * df["is_immediate_loading"]
    df["maxilla_augmentation"] = df["is_maxilla"] * df["bone_augmentation"]

    return df

def agregar_features_bruxismo_biomecanica(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["bruxism_short_implant"] = df["bruxism"] * df["short_implant_flag"]
    df["bruxism_narrow_implant"] = df["bruxism"] * df["narrow_implant_flag"]
    df["bruxism_short_narrow_implant"] = df["bruxism"] * df["short_and_narrow_implant"]

    df["bruxism_high_torque"] = df["bruxism"] * df["high_torque_flag"]
    df["bruxism_low_torque"] = df["bruxism"] * df["low_torque_flag"]

    df["bruxism_immediate_loading"] = df["bruxism"] * df["is_immediate_loading"]
    df["bruxism_overdenture"] = df["bruxism"] * df["is_overdenture"]
    df["bruxism_bridge"] = df["bruxism"] * df["is_bridge"]

    df["biomechanical_risk_score"] = (
        df["bruxism"]
        + df["poor_bone_flag"]
        + df["is_maxilla"]
        + df["short_implant_flag"]
        + df["narrow_implant_flag"]
        + df["is_immediate_loading"]
    )

    return df

def agregar_features_protocolo(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["immediate_placement_and_loading"] = (
        df["is_immediate_placement"] * df["is_immediate_loading"]
    )

    df["immediate_placement_early_loading"] = (
        df["is_immediate_placement"] * df["is_early_loading"]
    )

    df["delayed_placement_immediate_loading"] = (
        df["is_delayed_placement"] * df["is_immediate_loading"]
    )

    df["single_crown_immediate_loading"] = df["is_single_crown"] * df["is_immediate_loading"]
    df["bridge_immediate_loading"] = df["is_bridge"] * df["is_immediate_loading"]
    df["overdenture_immediate_loading"] = df["is_overdenture"] * df["is_immediate_loading"]

    return df

def agregar_features_paciente(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["systemic_risk_score"] = (
        df["diabetes"]
        + df["vitamin_d_deficiency"]
        + df["smoker_int"]
    )

    df["inflammatory_risk_score"] = (
        df["history_periodontitis"]
        + df["fair_or_poor_hygiene"]
        + df["smoker_int"]
        + df["diabetes"]
    )

    df["age_over_60"] = (df["age"] >= 60).astype(int)
    df["age_over_70"] = (df["age"] >= 70).astype(int)
    df["age_x_systemic_risk"] = df["age"] * df["systemic_risk_score"]
    df["age_x_inflammatory_risk"] = df["age"] * df["inflammatory_risk_score"]

    df["implants_per_patient"] = df.groupby("patient_id")["patient_id"].transform("count")
    df["multiple_implants_patient"] = (df["implants_per_patient"] > 1).astype(int)

    df["multiple_implants_systemic_risk"] = (
        df["multiple_implants_patient"] * df["systemic_risk_score"]
    )

    return df

def agregar_features_protocolo_agresivo_corregido(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    placement_aggressiveness = 2 - df["placement_timing"]
    loading_aggressiveness = 2 - df["loading_protocol"]

    df["protocol_aggressiveness_corrected"] = (
        placement_aggressiveness + loading_aggressiveness
    )

    df["immediate_full_protocol"] = (
        df["is_immediate_placement"] * df["is_immediate_loading"]
    )

    df["aggressive_protocol_poor_bone"] = (
        (df["protocol_aggressiveness_corrected"] >= 3).astype(int)
        * df["poor_bone_flag"]
    )

    df["aggressive_protocol_maxilla"] = (
        (df["protocol_aggressiveness_corrected"] >= 3).astype(int)
        * df["is_maxilla"]
    )

    df["aggressive_protocol_bruxism"] = (
        (df["protocol_aggressiveness_corrected"] >= 3).astype(int)
        * df["bruxism"]
    )

    return df

def agregar_features_torque_minimo(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    torque = df["insertion_torque_ncm"]

    df["torque_below_20"] = (torque < 20).astype(int)
    df["torque_above_45"] = (torque > 45).astype(int)
    df["torque_outside_midrange"] = ((torque < 20) | (torque > 45)).astype(int)

    df["torque_below_20_poor_bone"] = df["torque_below_20"] * df["poor_bone_flag"]
    df["torque_below_20_immediate_loading"] = (
        df["torque_below_20"] * df["is_immediate_loading"]
    )
    df["torque_above_45_bruxism"] = df["torque_above_45"] * df["bruxism"]

    return df

def agregar_features_biomecanica_compacta(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["compact_biomechanical_load_score"] = (
        df["bruxism"]
        + df["short_implant_flag"]
        + df["narrow_implant_flag"]
        + df["is_immediate_loading"]
        + df["is_overdenture"]
    )

    df["bruxism_geometry_compromise"] = (
        df["bruxism"] * df["short_and_narrow_implant"]
    )

    df["bruxism_immediate_overdenture"] = (
        df["bruxism"] * df["is_immediate_loading"] * df["is_overdenture"]
    )

    df["compact_load_poor_bone"] = (
        (df["compact_biomechanical_load_score"] >= 3).astype(int)
        * df["poor_bone_flag"]
    )

    return df

def agregar_features_triadas_cross_domain(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["triad_diabetes_smoking_poor_bone"] = (
        df["diabetes"] * df["smoker_int"] * df["poor_bone_flag"]
    )

    df["triad_periodontitis_smoking_poor_hygiene"] = (
        df["history_periodontitis"] * df["smoker_int"] * df["poor_hygiene_flag"]
    )

    df["triad_bruxism_narrow_immediate_loading"] = (
        df["bruxism"] * df["narrow_implant_flag"] * df["is_immediate_loading"]
    )

    df["triad_poor_bone_maxilla_immediate_placement"] = (
        df["poor_bone_flag"] * df["is_maxilla"] * df["is_immediate_placement"]
    )

    df["triad_augmentation_poor_bone_immediate_loading"] = (
        df["bone_augmentation"] * df["poor_bone_flag"] * df["is_immediate_loading"]
    )

    return df

def agregar_categoricas_combinadas_experimentales(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["exp_bone_protocol_group"] = (
        "bone_" + df["bone_quality"].astype(str)
        + "__place_" + df["placement_timing"].astype(str)
        + "__load_" + df["loading_protocol"].astype(str)
    ).astype("category")

    df["exp_smoking_hygiene_group"] = (
        "smoke_" + df["smoking_status"].astype(str)
        + "__hygiene_" + df["oral_hygiene"].astype(str)
    ).astype("category")

    df["exp_jaw_geometry_group"] = (
        df["jaw_location"].astype(str)
        + "__short_" + df["short_implant_flag"].astype(str)
        + "__narrow_" + df["narrow_implant_flag"].astype(str)
    ).astype("category")

    df["exp_restoration_protocol_group"] = (
        df["restoration_type"].astype(str)
        + "__place_" + df["placement_timing"].astype(str)
        + "__load_" + df["loading_protocol"].astype(str)
    ).astype("category")

    return df

def agregar_features_protocolo_agresivo_lite(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    placement_aggressiveness = 2 - df["placement_timing"]
    loading_aggressiveness = 2 - df["loading_protocol"]

    df["protocol_aggressiveness_corrected"] = (
        placement_aggressiveness + loading_aggressiveness
    )

    df["protocol_aggressiveness_high"] = (
        df["protocol_aggressiveness_corrected"] >= 3
    ).astype(int)

    return df

def agregar_features_biologico_severo_compacto(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["severe_bio_inflammatory_score"] = (
        df["diabetes"]
        + df["heavy_smoker"]
        + df["poor_hygiene_flag"]
        + df["history_periodontitis"]
        + df["type4_bone_flag"]
    )

    df["severe_bio_inflammatory_flag"] = (
        df["severe_bio_inflammatory_score"] >= 3
    ).astype(int)

    df["heavy_smoking_periodontitis"] = (
        df["heavy_smoker"] * df["history_periodontitis"]
    )

    df["diabetes_poor_hygiene"] = (
        df["diabetes"] * df["poor_hygiene_flag"]
    )

    return df