; The external archive avoids the single-executable size limit for CUDA builds.
; Never start a network download: require and verify the payload at initialization.
!macro customInit
  IfFileExists "$EXEDIR\${APP_64_NAME}" package_present
    MessageBox MB_OK|MB_ICONSTOP "Please extract the complete Lakes offline ZIP first. Keep this installer next to ${APP_64_NAME}."
    Abort
  package_present:
    ${StdUtils.HashFile} $R0 "SHA2-512" "$EXEDIR\${APP_64_NAME}"
    ${If} $R0 != "${APP_64_HASH}"
      MessageBox MB_OK|MB_ICONSTOP "The Lakes data archive is incomplete or damaged. Extract the complete offline ZIP again."
      Abort
    ${EndIf}
!macroend
