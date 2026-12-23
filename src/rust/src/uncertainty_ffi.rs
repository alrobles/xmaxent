use savvy::{
    ListSexp, OwnedIntegerSexp, OwnedListSexp, OwnedRealSexp, RealSexp, Sexp, savvy,
};
use xmaxent_core::UncertaintyModel;

use crate::ffi::XMaxentSpace;
use crate::helpers::{list_to_env_vecs_allow_na, to_i32, to_savvy_err};

#[savvy]
pub struct XMaxentUncertainty {
    model: UncertaintyModel,
}

#[savvy]
impl XMaxentUncertainty {
    pub fn info(&self) -> savvy::Result<Sexp> {
        let act_1based: Vec<i32> = self
            .model
            .active_indices
            .iter()
            .map(|&j| to_i32(j + 1))
            .collect::<savvy::Result<_>>()?;
        let mut out = OwnedListSexp::new(8, true)?;
        let _ = out.set_name_and_value(
            0,
            "nobs",
            OwnedIntegerSexp::try_from_scalar(to_i32(self.model.nobs)?)?,
        );
        let _ = out.set_name_and_value(
            1,
            "eff_rank",
            OwnedIntegerSexp::try_from_scalar(to_i32(self.model.eff_rank)?)?,
        );
        let _ = out.set_name_and_value(
            2,
            "log_normalizer",
            OwnedRealSexp::try_from_scalar(self.model.log_normalizer)?,
        );
        let _ = out.set_name_and_value(
            3,
            "entropy",
            OwnedRealSexp::try_from_scalar(self.model.entropy)?,
        );
        let _ = out.set_name_and_value(
            4,
            "active_indices",
            OwnedIntegerSexp::try_from_slice(&act_1based)?,
        );
        let _ = out.set_name_and_value(
            5,
            "f_bar",
            OwnedRealSexp::try_from_slice(&self.model.f_bar)?,
        );
        let _ = out.set_name_and_value(
            6,
            "grad_entropy",
            OwnedRealSexp::try_from_slice(&self.model.grad_entropy)?,
        );
        let _ = out.set_name_and_value(
            7,
            "eigenvalues",
            OwnedRealSexp::try_from_slice(&self.model.eigenvalues)?,
        );
        Ok(out.into())
    }

    pub fn score(&self, newdata: ListSexp, clamp: bool) -> savvy::Result<Sexp> {
        let env_cols = list_to_env_vecs_allow_na(newdata)?;
        let res = self.model.score(&env_cols, clamp).map_err(to_savvy_err)?;
        let mut out = OwnedListSexp::new(5, true)?;
        let _ = out.set_name_and_value(0, "eta", OwnedRealSexp::try_from_slice(&res.eta)?);
        let _ = out.set_name_and_value(1, "se_link", OwnedRealSexp::try_from_slice(&res.se_link)?);
        let _ = out.set_name_and_value(
            2,
            "se_log_raw",
            OwnedRealSexp::try_from_slice(&res.se_log_raw)?,
        );
        let _ = out.set_name_and_value(
            3,
            "se_cloglog_lp",
            OwnedRealSexp::try_from_slice(&res.se_cloglog_lp)?,
        );
        let _ = out.set_name_and_value(
            4,
            "leverage",
            OwnedRealSexp::try_from_slice(&res.leverage)?,
        );
        Ok(out.into())
    }
}

pub(crate) fn build_space_uncertainty(
    sp: &mut XMaxentSpace,
    lambdas: RealSexp,
    ridge: f64,
) -> savvy::Result<XMaxentUncertainty> {
    let lam_slice = if lambdas.is_empty() {
        sp.space.lambdas_slice().to_vec()
    } else {
        lambdas.as_slice().to_vec()
    };
    let model = UncertaintyModel::from_space(
        &mut sp.space,
        &sp.meta,
        sp.env_names.len(),
        &lam_slice,
        ridge,
    )
    .map_err(to_savvy_err)?;
    Ok(XMaxentUncertainty { model })
}
