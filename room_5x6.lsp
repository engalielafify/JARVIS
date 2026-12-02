;; Draw a 5 m x 6 m room (units: mm). Load with APPLOAD, then type ROOM56.
(defun c:ROOM56 (/ p)
  (command "_.RECTANG" '(0 0) '(5000 6000))
  (command "_.TEXT" "_J" "_MC" '(2500 3000) 250 0 "ROOM 5 x 6 m")
  (command "_.ZOOM" "_E")
  (princ)
)
