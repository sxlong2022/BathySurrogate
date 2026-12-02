import numpy as np
from typing import Dict, Any
import logging
import yaml
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import KFold
from scipy.interpolate import RegularGridInterpolator

logger = logging.getLogger(__name__)

class ClassicModels:
    """Classic and enhanced machine learning models for bathymetry inversion."""
    
    def __init__(self, config_path: str = 'configs/classic_models.yaml'):
        """Initialize classic bathymetry inversion models."""
        self.config_path = Path(config_path)
        self.load_config()
        self.llm_model = LinearRegression()
        self.rf_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=3,
            random_state=42
        )
    
    def load_config(self) -> None:
        """Load configuration file."""
        try:
            if not self.config_path.exists():
                logger.warning(f"Configuration file {self.config_path} not found, using default parameters")
                self._set_default_params()
                return
                
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            # Get RF model parameters
            rf_config = config.get('rf_params', {})
            model_params = rf_config.get('model_params', {})
            
            # Update RF model parameters
            self.rf_model = RandomForestRegressor(
                n_estimators=model_params.get('n_estimators', 500),
                max_depth=model_params.get('max_depth', 25),
                min_samples_split=model_params.get('min_samples_split', 2),
                min_samples_leaf=model_params.get('min_samples_leaf', 1),
                max_features=model_params.get('max_features', 'sqrt'),
                bootstrap=model_params.get('bootstrap', True),
                random_state=model_params.get('random_state', 42),
                n_jobs=model_params.get('n_jobs', -1),
                oob_score=model_params.get('oob_score', True)
            )
            
            # Save feature engineering parameters
            self.rf_params = {
                'feature_engineering': rf_config.get('feature_engineering', {
                    'normalization': {'use_standard_scaling': True},
                    'band_ratio': {'use_log_transform': True},
                    'depth_index': {'use_normalized_bands': True}
                }),
                'stats': {},  # Updated during training
                'feature_importances': {}  # Updated during training
            }
            
        except Exception as e:
            logger.error(f"Failed to load configuration file: {str(e)}")
            self._set_default_params()
    
    def _set_default_params(self) -> None:
        """Set default parameters."""
        self.llm_params = {}
        self.rf_params = {
            'stats': {},
            'feature_importances': {},
            'enhanced': False,
        }
    def _nearest_features(self, coords, train_coords, train_depths, exclude_self=True):
        """Extract nearest training sounding features: [distance, depth]. If exclude_self=True, excludes coincident points."""
        if train_coords is None or len(train_coords) == 0:
            return np.zeros((len(coords), 2))
        d = np.sqrt(((train_coords[None, :, :] - coords[:, None, :]) ** 2).sum(axis=-1))  # (N, M)
        if exclude_self:
            # Exclude self: points with matching coordinates on diagonal
            for i in range(len(coords)):
                match = np.where((train_coords == coords[i]).all(axis=1))[0]
                if len(match) > 0:
                    d[i, match[0]] = np.inf
        j = np.argmin(d, axis=1)
        dist = np.take_along_axis(d, j[:, None], axis=1)[:, 0]
        depth = train_depths[j]
        return np.column_stack([dist, depth])
    @staticmethod
    def sample_gebco_depth(gebco_band: np.ndarray, coords: np.ndarray) -> np.ndarray:
        """Bilinearly sample GEBCO bathymetric depth (land clipped to 0 m) at normalized [0,1] coords."""
        depth_grid = np.maximum(-np.asarray(gebco_band, dtype=float), 0.0)
        H_g, W_g = depth_grid.shape
        interp = RegularGridInterpolator(
            (np.linspace(0.0, 1.0, H_g), np.linspace(0.0, 1.0, W_g)),
            depth_grid,
            method='linear',
            bounds_error=False,
            fill_value=None,
        )
        coords_arr = np.asarray(coords, dtype=float)
        return np.maximum(interp(coords_arr), 0.0)

    def train_rf(self, blue_band: np.ndarray, green_band: np.ndarray, depth: np.ndarray,
                 gebco_band: np.ndarray = None, coords: np.ndarray = None,
                 use_enhanced: bool = False) -> float:
        """Train Random Forest model.

        Args:
            blue_band: Blue band reflectance grid or array.
            green_band: Green band reflectance grid or array.
            depth: Observed soundings in meters.
            gebco_band: GEBCO bathymetric grid for enhanced spatial features.
            coords: Normalized observation coordinates (N, 2).
            use_enhanced: Whether to use 12-feature enhanced specification (spectral + GEBCO + spatial + NN).
        """
        try:
            # 1. Data validation
            valid_mask = np.logical_and.reduce((
                ~np.isnan(blue_band),
                ~np.isnan(green_band),
                ~np.isnan(depth),
                blue_band > 0,
                green_band > 0,
                depth >= 0.1,
                depth <= 75.0
            ))
        
            def _safe_std(arr: np.ndarray) -> float:
                s = float(np.std(arr))
                return s if s > 1e-12 else 1.0

            blue_mean = float(np.mean(blue_band[valid_mask]))
            blue_std = _safe_std(blue_band[valid_mask])
            green_mean = float(np.mean(green_band[valid_mask]))
            green_std = _safe_std(green_band[valid_mask])
            blue_norm = (blue_band - blue_mean) / blue_std
            green_norm = (green_band - green_mean) / green_std

            # 2.2 Band ratio features
            band_ratio = np.log(blue_band / green_band)
            br_mean = float(np.mean(band_ratio[valid_mask]))
            br_std = _safe_std(band_ratio[valid_mask])
            band_ratio_norm = (band_ratio - br_mean) / br_std

            # 2.3 Log-transformed features
            log_blue = np.log(blue_band)
            log_green = np.log(green_band)
            log_ratio = log_blue - log_green

            # 2.4 Depth index features
            di_denom = blue_norm + green_norm
            depth_index = np.divide(blue_norm - green_norm, di_denom, out=np.zeros_like(di_denom, dtype=float), where=np.abs(di_denom) > 1e-12)
            X = np.column_stack((
                blue_norm[valid_mask],
                green_norm[valid_mask],
                band_ratio_norm[valid_mask],
                log_blue[valid_mask],
                log_green[valid_mask],
                log_ratio[valid_mask],
                depth_index[valid_mask]
            ))
            feature_names = ['blue', 'green', 'band_ratio', 'log_blue', 
                            'log_green', 'log_ratio', 'depth_index']
            y = depth[valid_mask]
            # 2.5 Enhanced features: GEBCO + coordinates + nearest neighbor soundings
            enhanced_used = False
            if use_enhanced and gebco_band is not None:
                if len(gebco_band.shape) == 2 and coords is not None:
                    g_pts = self.sample_gebco_depth(gebco_band, coords)
                    X = np.column_stack([X, g_pts[valid_mask]])
                else:
                    g = np.maximum(-np.asarray(gebco_band, dtype=float), 0.0)
                    X = np.column_stack([X, g[valid_mask]])
                feature_names += ['gebco_depth']
                enhanced_used = True
            if use_enhanced and coords is not None:
                X = np.column_stack([X, coords[valid_mask, 0], coords[valid_mask, 1]])
                feature_names += ['coord_y', 'coord_x']
                # Nearest neighbor features (excluding self during training)
                nn = self._nearest_features(coords[valid_mask], coords[valid_mask], y, exclude_self=True)
                X = np.column_stack([X, nn])
                feature_names += ['nn_dist', 'nn_depth']
                enhanced_used = True
            # 3. Model hyperparameter configuration
            self.rf_model = RandomForestRegressor(
                n_estimators=500,
                max_depth=25,
                min_samples_split=2,
                min_samples_leaf=1,
                max_features='sqrt',
                bootstrap=True,
                random_state=42,
                n_jobs=-1,
                oob_score=True
            )
        
            # 4. Train model
            self.rf_model.fit(X, y)
            r2 = self.rf_model.score(X, y)
        
            # 5. Save feature importances and statistics
            importances = dict(zip(feature_names, self.rf_model.feature_importances_))
            self.rf_params = {
                'stats': {
                    'blue_mean': blue_mean,
                    'blue_std': blue_std,
                    'green_mean': green_mean,
                    'green_std': green_std,
                    'band_ratio_mean': br_mean,
                    'band_ratio_std': br_std,
                },
                'feature_importances': importances,
                'feature_names': list(feature_names),
                'oob_score': float(self.rf_model.oob_score_),
                'enhanced': enhanced_used,
            }
            if use_enhanced and coords is not None:
                self.rf_params['train_coords'] = coords[valid_mask].copy()
                self.rf_params['train_depths'] = y.copy()
            # 6. Log training statistics
            logger.info(f"Training depth range: [{np.min(y):.2f}, {np.max(y):.2f}] m")
            logger.info(f"Blue band range: [{np.min(blue_band[valid_mask]):.2f}, {np.max(blue_band[valid_mask]):.2f}]")
            logger.info(f"Green band range: [{np.min(green_band[valid_mask]):.2f}, {np.max(green_band[valid_mask]):.2f}]")
            logger.info(f"Out-of-bag score: {self.rf_params['oob_score']:.4f}")
            for name, importance in importances.items():
                logger.info(f"Feature importance - {name}: {importance:.4f}")
            logger.info(f"Valid training samples: {len(y)}")
        
            return r2
        
        except Exception as e:
            logger.error(f"Random Forest training failed: {str(e)}")
            raise

    def predict_rf(self, blue_band: np.ndarray, green_band: np.ndarray,
                   gebco_band: np.ndarray = None) -> np.ndarray:
        """Predict bathymetry with Random Forest (automatically utilizes enhanced features if trained with them)."""
        try:
            stats = self.rf_params['stats']
        
            # 1. Feature engineering
            blue_std = float(stats['blue_std']) if float(stats['blue_std']) > 1e-12 else 1.0
            green_std = float(stats['green_std']) if float(stats['green_std']) > 1e-12 else 1.0
            br_std = float(stats['band_ratio_std']) if float(stats['band_ratio_std']) > 1e-12 else 1.0
            blue_norm = (blue_band - stats['blue_mean']) / blue_std
            green_norm = (green_band - stats['green_mean']) / green_std
        
            band_ratio = np.log(blue_band / green_band)
            band_ratio_norm = (band_ratio - stats['band_ratio_mean']) / br_std
        
            log_blue = np.log(blue_band)
            log_green = np.log(green_band)
            log_ratio = log_blue - log_green
        
            di_denom = blue_norm + green_norm
            depth_index = np.divide(blue_norm - green_norm, di_denom, out=np.zeros_like(di_denom, dtype=float), where=np.abs(di_denom) > 1e-12)
            H, W = blue_band.shape
            predictions = np.zeros((H, W))
           
            # 2. Data validation mask
            valid_mask = np.logical_and.reduce((
                ~np.isnan(blue_band),
                ~np.isnan(green_band),
                blue_band > 0,
                green_band > 0
            ))
        
            if np.any(valid_mask):
                # 3. Build feature matrix
                X = np.column_stack((
                    blue_norm[valid_mask],
                    green_norm[valid_mask],
                    band_ratio_norm[valid_mask],
                    log_blue[valid_mask],
                    log_green[valid_mask],
                    log_ratio[valid_mask],
                    depth_index[valid_mask]
                ))
                # 3.5 Enhanced features (consistent with training)
                use_enhanced = self.rf_params.get('enhanced', False)
                if use_enhanced:
                    fnames = self.rf_params.get('feature_names')
                    need_gebco = ('gebco_depth' in fnames) if fnames is not None else (gebco_band is not None)
                    need_coords = ('coord_y' in fnames) if fnames is not None else True
                    need_nn = ('nn_dist' in fnames) if fnames is not None else True
                    ys, xs = np.where(valid_mask)
                    coords_full = np.column_stack([ys / max(H - 1, 1), xs / max(W - 1, 1)])
                    if need_gebco:
                        if gebco_band is None:
                            raise ValueError("Enhanced RF grid prediction requires gebco_band.")
                        if np.ndim(gebco_band) == 2:
                            g_pts = self.sample_gebco_depth(gebco_band, coords_full)
                            X = np.column_stack([X, g_pts])
                        else:
                            g = np.maximum(-np.asarray(gebco_band, dtype=float), 0.0)
                            X = np.column_stack([X, g[valid_mask]])
                    if need_coords:
                        X = np.column_stack([X, coords_full[:, 0], coords_full[:, 1]])
                    if need_nn:
                        train_coords = self.rf_params.get('train_coords')
                        train_depths = self.rf_params.get('train_depths')
                        if train_coords is None or len(train_coords) == 0:
                            raise ValueError("Enhanced RF grid prediction requires fitted train_coords.")
                        nn = self._nearest_features(coords_full, train_coords, train_depths, exclude_self=False)
                        X = np.column_stack([X, nn])
                # 4. Predict
                pred = self.rf_model.predict(X)
            
                # 5. Populate predictions into grid
                predictions[valid_mask] = pred
            
                # 6. Apply depth range limits
                predictions[predictions < 0.1] = 0
                predictions[predictions > 75.0] = 75.0
            
                # 7. Apply land mask
                land_mask = ~valid_mask
                predictions[land_mask] = 0
        
            return predictions
        
        except Exception as e:
            logger.error(f"Random Forest prediction failed: {str(e)}")
            raise
    def predict_rf_points(self, blue_pts: np.ndarray, green_pts: np.ndarray,
                          gebco_band: np.ndarray = None, coords: np.ndarray = None) -> np.ndarray:
        """Predict bathymetry directly at continuous sounding coordinates (consistent with train_rf)."""
        stats = self.rf_params['stats']
        blue_pts = np.asarray(blue_pts, dtype=float)
        green_pts = np.asarray(green_pts, dtype=float)
        valid = np.isfinite(blue_pts) & np.isfinite(green_pts) & (blue_pts > 0) & (green_pts > 0)
        result = np.full(blue_pts.shape, np.nan, dtype=float)
        if not np.any(valid):
            return result
        b_v = blue_pts[valid]
        g_v = green_pts[valid]
        blue_std = float(stats['blue_std']) if float(stats['blue_std']) > 1e-12 else 1.0
        green_std = float(stats['green_std']) if float(stats['green_std']) > 1e-12 else 1.0
        br_std = float(stats['band_ratio_std']) if float(stats['band_ratio_std']) > 1e-12 else 1.0
        blue_norm = (b_v - stats['blue_mean']) / blue_std
        green_norm = (g_v - stats['green_mean']) / green_std
        band_ratio = np.log(b_v / g_v)
        band_ratio_norm = (band_ratio - stats['band_ratio_mean']) / br_std
        log_blue = np.log(b_v)
        log_green = np.log(g_v)
        log_ratio = log_blue - log_green
        di_denom = blue_norm + green_norm
        depth_index = np.divide(blue_norm - green_norm, di_denom, out=np.zeros_like(di_denom, dtype=float), where=np.abs(di_denom) > 1e-12)
        X = np.column_stack((blue_norm, green_norm, band_ratio_norm, log_blue, log_green, log_ratio, depth_index))
        if self.rf_params.get('enhanced', False):
            fnames = self.rf_params.get('feature_names')
            need_gebco = ('gebco_depth' in fnames) if fnames is not None else True
            need_coords = ('coord_y' in fnames) if fnames is not None else True
            need_nn = ('nn_dist' in fnames) if fnames is not None else True
            if need_gebco:
                if gebco_band is None:
                    raise ValueError("Enhanced RF point prediction requires gebco_band.")
                if np.ndim(gebco_band) == 2:
                    if coords is None:
                        raise ValueError("Enhanced RF point prediction requires coords for 2D gebco_band.")
                    g_pts = self.sample_gebco_depth(gebco_band, np.asarray(coords, dtype=float)[valid])
                else:
                    g_pts = np.maximum(-np.asarray(gebco_band, dtype=float)[valid], 0.0)
                X = np.column_stack([X, g_pts])
            if need_coords:
                if coords is None:
                    raise ValueError("Enhanced RF point prediction requires coords.")
                c_v = np.asarray(coords, dtype=float)[valid]
                X = np.column_stack([X, c_v[:, 0], c_v[:, 1]])
            if need_nn:
                train_coords = self.rf_params.get('train_coords')
                train_depths = self.rf_params.get('train_depths')
                if coords is None or train_coords is None or len(train_coords) == 0:
                    raise ValueError("Enhanced RF point prediction requires coords and fitted train_coords.")
                c_v = np.asarray(coords, dtype=float)[valid]
                nn = self._nearest_features(c_v, train_coords, train_depths, exclude_self=False)
                X = np.column_stack([X, nn])
        result[valid] = np.clip(self.rf_model.predict(X), 0.1, 75.0)
        return result


    def predict(self, sentinel_data: Dict[str, np.ndarray], method: str = 'rf', gebco_data: np.ndarray = None) -> np.ndarray:
        """Predict bathymetry time series across frames."""
        try:
            blue = sentinel_data['blue']   
            green = sentinel_data['green'] 
            T, H, W = blue.shape
            
            predictions = np.zeros((T, H, W))
            
            for t in range(T):
                if method.lower() == 'llm':
                    predictions[t] = self.predict_llm(blue[t], green[t])
                elif method.lower() == 'rf':
                    gb_t = gebco_data[t] if (gebco_data is not None and np.ndim(gebco_data) == 3) else gebco_data
                    predictions[t] = self.predict_rf(blue[t], green[t], gebco_band=gb_t)
                else:
                    raise ValueError(f"Unsupported method: {method}")
            return predictions[:, np.newaxis, :, :]
            
        except Exception as e:
            logger.error(f"Classic model prediction failed: {str(e)}")
            raise