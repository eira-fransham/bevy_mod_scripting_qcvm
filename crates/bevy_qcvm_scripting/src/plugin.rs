//! The plugin.

use bevy_app::{App, Plugin, PreUpdate};
use bevy_asset::{AssetApp, AssetServer};

use crate::{
    QcBuiltinRegistry, QcCompileCache, QcEntity, QcField, QcFunction, QcOwnedBy, QcProgs,
    QcProgsLoader, QcWorldspawn, vm::load_progs,
};

/// Adds QuakeC scripting.
///
/// With Bevy's `AssetPlugin` (which must be added first), `.dat` files load as [`QcProgs`], and
/// worldspawns with a [`QcProgsHandle`](crate::QcProgsHandle) load their VM when it loads or
/// changes. Without it, load VMs with [`load_vm`](crate::load_vm).
#[derive(Default)]
pub struct QcScriptingPlugin;

impl Plugin for QcScriptingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<QcBuiltinRegistry>()
            .init_resource::<QcCompileCache>()
            .register_type::<QcEntity>()
            .register_type::<QcWorldspawn>()
            .register_type::<QcOwnedBy>()
            .register_type::<QcField>()
            .register_type::<QcFunction>()
            .register_type::<qcvm::QcString>();

        if app.world().contains_resource::<AssetServer>() {
            app.init_asset::<QcProgs>()
                .init_asset_loader::<QcProgsLoader>()
                .add_systems(PreUpdate, load_progs);
        }
    }
}
