despiking_method_rflux <- function(x, wsignal, wscale, wby=1, zth=5){
	## x vector
	## wsignal the window width used to estimate the underlying signal
	## wscale the window width used to estimate the local scale paramater
	## wby calculate the scale parameter at every by-th point rather than every point (default=1). 
    ##  Large values of wby reduce the computational time but can introduce bias in the scale parameter estimation.
	## zth  the threshold value of the z-sigma rule
	N <- length(x)
	na_index <- which(is.na(x))

    x_c <- zoo::na.locf(zoo::na.locf(x, na.rm=FALSE), fromLast=TRUE)
    nL <- length(x)
    noise <- rnorm(nL, 0, abs(0.0001*x_c))
    x_raw <- x_c + noise ## In case of repeated consecutive values, the rm filter computation might return an error/warning. To prevent/avoid it a small amount of noise is added to the original data.
    
    ## Repeated Median Filter
    mod_rm <- rm.filter(x_raw, width=wsignal)
    fit_rm <- mod_rm$level$RM
    
    ## Scale estimation (in case of any error during rm filter computation, the scale parameter is estimated on differenced data)
    ifelse(length(which(is.na(fit_rm))) > 1,
    {res <- c(NA, diff(x_c));
        lbound <- Qn(na.omit(res));
        sigma_est_base <- zoo::na.locf(zoo::na.locf(zoo::na.approx(rollapply(res, width=wscale, by=wby, function(x) Qn(x), fill=NA), na.rm=FALSE), na.rm=FALSE), fromLast=TRUE);
        sigma_est <- replace(sigma_est_base, which(sigma_est_base < lbound), lbound)
        },
    {res <- x_c - fit_rm;
    lbound <- max(Qn(na.omit(res)),0.01); ## minimum threshold bound for the scale parameter set equal to 0.01
    sigma_est_base <- zoo::na.locf(zoo::na.locf(zoo::na.approx(rollapply(res, width=wscale, by=wby, function(x) Qn(na.omit(x)), fill=NA), na.rm=FALSE), na.rm=FALSE), fromLast=TRUE);
    sigma_est <- replace(sigma_est_base, which(sigma_est_base < lbound), lbound)
    })

    ## Outlier detection and removal
    spike_index <- which(abs(res) > zth*sigma_est)
    n_spike <- length(spike_index)
    ts_cleaned <- replace(x, spike_index, fit_rm[spike_index])	

    ## Output building
    return(list("ts_cleaned"=ts_cleaned,"spike_loc"=spike_index))
}
