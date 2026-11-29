      subroutine fftfit(prof,s,phi,nmax,shift,eshift,snr,esnr,b,errb
     $     ,ngood)

C  Fourier transform domain routine for determining pulse TOAs.
C  Input data:
C    prof(nmax)    profile
C    s(nh)        standard profile amplitude
C    phi(nh)         standard profile phase
C    nmax        length of prof

C  Outputs:
C    shift        shift required to align std with prof, in bins
C    eshift            uncertainty in shift
C    snr        signal to noise ratio of prof
C    esnr        uncertainty in snr

C  Method:
C  It is assumed that prof(j)=a + b*std(j-tau) + noise(j), where the
C  (j-tau) subscript is supposed to mean that the time-shift between the
C  observed and standard profiles need not be an integer number of bins.
C  The algorithm is a straightforward Chi-squared minimization with respect
C  to a, b, and tau.  (The result for a, being of no physical or instrumental
C  interest, is not actually evaluated -- though it easily could be.)
C  First and second partial derivatives of Chisqr with respect to b and tau
C  are computed, and used to evaluate s, snr, and their "standard errors,"
C  or one-sigma uncertainties.  The only special trick is that the expression
C  for the best-fit value of tau defines it implicitly, and cannot be solved
C  analytically.  It is solved numerically instead, finding the minimum of
C  Chisqr near a best guess from a CCF at 32 lags done in the Fourier domain.

C  Also note that it may
C  be desirable to return the scale factor b relating prof to std, instead
C  of snr.  In that case you could also return the noise estimate rms.

C  Modifications (fftfit package):
C    * Work arrays are sized from nmax instead of a fixed MAXSAM=8192,
C      so profiles longer than 8192 bins no longer overflow.
C    * nsum0 is at least 1. Previously templates with ngood < 4 (smooth
C      or sinusoidal profiles) gave nsum0=0, hence dtau=0.2/0 and a
C      guaranteed bailout.
C    * Every output is set on the failure paths, and divisions by a zero
C      rms or scale factor are guarded.
C    * For ngood < 4 the noise (rms) is estimated from the harmonics above
C      ngood, since the fitted harmonics leave too few degrees of freedom.
C      Results for ngood >= 4 are unchanged.

      parameter (twopi=6.2831853)
      real*4 prof(nmax),s(*),phi(*)
      real*4 p(nmax/2),theta(nmax/2),r(nmax/2),tmp(nmax/2)
      complex cp(0:nmax/2)
      logical low,high

C        if (phi(1).ne.0) then
C          print *,' Phase of fundamental not zero, check .hm file'
C          stop
C        end if

      nh=nmax/2
      sum=0.
      do 1 i=nh/2+1,nh
         sum=sum+s(i)
 1    continue
      ave=2*sum/nh

      do 2 i=1,nh
         if(s(i).lt.ave) go to 3
 2    continue
 3    ngood=i-1

C  No significant harmonics in the template: nothing to fit.
      if (ngood.lt.1) go to 999

      call cprof(prof,nmax,nh,cp,p,theta)
      do 10 k=1,nh
         tmp(k)=p(k)*s(k)
C     write(13,1010) k,s(k),phi(k),p(k),theta(k)
 1010    format(i5,4f10.5)
 10      r(k)=theta(k)-phi(k)

      fac=nmax/twopi

      call fccf(tmp,r,shift)

C  The "DO 60" loop solves the transcendental equation yielding the best-fit
C  value of tau.

      tau=shift
      nsum0=max(1,min(16,ngood/4))
      do 60 nsum=nsum0,ngood
         dtau=0.2/nsum
         edtau=0.01/nsum
         if (nsum.gt.(nh/2.+.5)) edtau=1.e-4

         ntries=0
         low=.false.
         high=.false.
 50      ftau=dchisqr(tau,tmp,r,nsum)
         ntries=ntries+1
         if(ftau.lt.0.0) then
            a=tau
            fa=ftau
            tau=tau+dtau
            low=.true.
         else
            b=tau
            fb=ftau
            tau=tau-dtau
            high=.true.
         end if
         if (ntries.gt.100) go to 999
         if (low.neqv.high) go to 50
         tau=zbrent(a,b,fa,fb,edtau,tmp,r,nsum)
 60   continue

      s1=0.
      s2=0.
      s3=0.
      do 80 k=1,ngood
         cosfac=cos(-r(k)+k*tau)
         s1=s1 + tmp(k)*cosfac
         s2=s2 + s(k)**2
 80      s3=s3 + k**2 *tmp(k)*cosfac
      b=s1/s2

C  Noise estimate from the residuals of the fitted harmonics. With fewer
C  than 4 good harmonics there are too few degrees of freedom (none at
C  all for ngood=1), so the noise is instead estimated from the
C  harmonics above ngood, where the template has no significant power.
      nlo=1
      nhi=ngood
      if (ngood.lt.4 .and. nh.gt.ngood) then
         nlo=ngood+1
         nhi=nh
      end if
      s1=0.
      do 90 k=nlo,nhi
         sq=p(k)**2-2.*b*p(k)*s(k)*cos(r(k)-k*tau)+(b*s(k))**2
 90      s1=s1+sq
      rms=sqrt(max(s1,0.0)/(nhi-nlo+1))
      errb=rms/sqrt(2.0*s2)
      errtau=0.0                ! ###
      if(s3.gt.0.0 .and. b.gt.0.0) errtau=rms/sqrt(2.0*b*s3)
      snr=0.0
      if(rms.gt.0.0) snr=2.0*sqrt(2.0*nh)*b/rms
      shift=fac*tau
      eshift=fac*errtau
      esnr=0.0
      if(b.ne.0.0) esnr=snr*errb/b
      return

C  Failure: flag it the way TEMPO/PRESTO do (shift=0, eshift=999).
 999  shift=0.
      eshift=999.
      snr=0.
      esnr=0.
      b=0.
      errb=0.
      return
      end
